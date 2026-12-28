import math
import threading
import uuid

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.v1.query import get_rag_generation_service
from app.api.v1.query import router as query_router
from app.generation.citation_verifier import (
    CitationVerificationReport,
    ClaimVerifier,
    score_abstention_accuracy,
    score_multi_hop_accuracy,
    split_into_claims,
)
from app.generation.llm_client import LLMResponse
from app.generation.prompts import ABSTENTION_PHRASE
from app.generation.service import RAGGenerationService
from app.retrieval.config import RetrievalResult, RetrievedChunk
from tests.test_generation import FakeLLMClient, FakeRetriever, parse_sse_events


def make_chunk(
    passage_id: str,
    *,
    paper_id: str | None = None,
    arxiv_id: str = "1706.03762",
    title: str = "Attention Is All You Need",
    page_number: int = 3,
    section_title: str = "3.2 Attention",
    text: str = "Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    rank: int = 1,
    score: float = 0.95,
) -> RetrievedChunk:
    return RetrievedChunk(
        passage_id=passage_id,
        paper_id=paper_id or str(uuid.uuid4()),
        arxiv_id=arxiv_id,
        title=title,
        page_number=page_number,
        section_title=section_title,
        text=text,
        score=score,
        rank=rank,
        metadata={"categories": ["cs.CL"]},
    )


class FakeReranker:
    def __init__(self, scores_by_pair: dict[tuple[str, str], float] | None = None) -> None:
        self._scores_by_pair = scores_by_pair or {}
        self.calls: list[tuple[str, list[str]]] = []
        self.thread_ids: list[int] = []

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        self.thread_ids.append(threading.get_ident())
        return [self._scores_by_pair.get((query, passage), -2.5) for passage in passages]


def test_supported_cited_claim_metrics() -> None:
    chunk_a = make_chunk(
        "1706.03762:p3:c0",
        paper_id="paper-attention",
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        page_number=3,
        section_title="3.2 Attention",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    chunk_b = make_chunk(
        "2005.11401:p2:c1",
        paper_id="paper-rag",
        arxiv_id="2005.11401",
        title="Retrieval-Augmented Generation",
        page_number=2,
        section_title="2 Methods",
        text="RAG combines parametric and non-parametric memory for knowledge-intensive tasks.",
        rank=2,
    )
    verifier = ClaimVerifier()
    answer = (
        "Scaled dot-product attention divides queries and keys [C1]. "
        "RAG combines parametric and non-parametric memory [C1, C2]."
    )
    report = verifier.verify(answer, [chunk_a, chunk_b])

    assert report.abstained is False
    assert len(report.claims) == 2
    assert report.claims[0].cited_markers == ["[C1]"]
    assert report.claims[0].invalid_markers == []
    assert report.claims[0].supported is True
    assert report.claims[0].entailment_score is not None
    assert report.claims[1].cited_markers == ["[C1]", "[C2]"]

    assert report.citation_coverage == pytest.approx(1.0)
    assert report.unsupported_claim_rate == pytest.approx(0.0)
    assert report.citation_recall is None
    assert [c.marker for c in report.citations] == ["[C1]", "[C2]"]
    assert report.citations[0].paper_id == "paper-attention"
    assert report.citations[0].arxiv_id == "1706.03762"
    assert report.citations[0].page_number == 3
    assert report.citations[0].section_title == "3.2 Attention"
    assert report.citations[0].passage_id == "1706.03762:p3:c0"
    assert "sqrt(d_k)" in report.citations[0].excerpt

    single_report = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1].",
        [chunk_a],
    )
    assert single_report.citation_precision == pytest.approx(1.0)
    assert single_report.citation_coverage == pytest.approx(1.0)
    assert single_report.unsupported_claim_rate == pytest.approx(0.0)

    multi_marker = verifier.verify(
        "Scaled dot-product attention combines parametric memory [C1][C2].",
        [chunk_a, chunk_b],
    )
    assert multi_marker.claims[0].cited_markers == ["[C1]", "[C2]"]
    assert multi_marker.citation_precision == pytest.approx(1.0)
    assert multi_marker.citation_coverage == pytest.approx(1.0)
    assert multi_marker.unsupported_claim_rate == pytest.approx(0.0)


def test_uncited_factual_claim_drops_coverage_and_raises_unsupported_rate() -> None:
    chunk = make_chunk(
        "1706.03762:p3:c0",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    verifier = ClaimVerifier()
    answer = (
        "Scaled dot-product attention divides queries and keys [C1]. "
        "Training takes twelve hours on eight GPUs."
    )
    report = verifier.verify(answer, [chunk])

    assert len(report.claims) == 2
    assert report.claims[0].supported is True
    assert report.claims[1].cited_markers == []
    assert report.claims[1].invalid_markers == []
    assert report.claims[1].supported is False
    assert report.claims[1].entailment_score is None
    assert report.citation_precision == pytest.approx(1.0)
    assert report.citation_coverage == pytest.approx(0.5)
    assert report.unsupported_claim_rate == pytest.approx(0.5)

    all_uncited = verifier.verify("Training takes twelve hours on eight GPUs.", [chunk])
    assert all_uncited.citation_precision is None
    assert all_uncited.citation_coverage == pytest.approx(0.0)
    assert all_uncited.unsupported_claim_rate == pytest.approx(1.0)


def test_out_of_range_marker_recorded_as_invalid_without_throwing() -> None:
    chunk = make_chunk(
        "1706.03762:p3:c0",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    verifier = ClaimVerifier()

    only_invalid = verifier.verify("Attention uses sqrt(d_k) scaling [C99].", [chunk])
    assert len(only_invalid.claims) == 1
    assert only_invalid.claims[0].cited_markers == []
    assert only_invalid.claims[0].invalid_markers == ["[C99]"]
    assert only_invalid.claims[0].supported is False
    assert only_invalid.claims[0].entailment_score is None
    assert only_invalid.citations == []
    assert only_invalid.citation_precision == pytest.approx(0.0)
    assert only_invalid.citation_coverage == pytest.approx(0.0)
    assert only_invalid.unsupported_claim_rate == pytest.approx(1.0)

    mixed = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1][C99].",
        [chunk],
    )
    assert mixed.claims[0].cited_markers == ["[C1]"]
    assert mixed.claims[0].invalid_markers == ["[C99]"]
    assert mixed.claims[0].supported is True
    assert mixed.citation_precision == pytest.approx(0.5)
    assert mixed.citation_coverage == pytest.approx(1.0)
    assert mixed.unsupported_claim_rate == pytest.approx(0.0)


async def test_unrelated_passage_fails_entailment_with_reranker_and_lexical_fallback() -> None:
    chunk_attention = make_chunk(
        "1706.03762:p3:c0",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    chunk_cnn = make_chunk(
        "1512.03385:p4:c0",
        arxiv_id="1512.03385",
        title="Deep Residual Learning",
        text="Convolutional residual blocks improve ImageNet classification optimization.",
        rank=2,
    )

    lexical_verifier = ClaimVerifier()
    bad_lexical = lexical_verifier.verify(
        "Scaled dot-product attention divides queries and keys [C2].",
        [chunk_attention, chunk_cnn],
    )
    assert bad_lexical.claims[0].supported is False
    assert bad_lexical.citation_precision == pytest.approx(0.0)
    assert bad_lexical.citation_coverage == pytest.approx(0.0)
    assert bad_lexical.unsupported_claim_rate == pytest.approx(1.0)

    negated_claim = "Scaled dot-product attention never divides queries and keys."
    reranker = FakeReranker(
        scores_by_pair={
            (negated_claim, chunk_attention.text): -3.2,
            ("Transformers avoid recurrence.", chunk_attention.text): 2.8,
            ("Non-finite claim.", chunk_cnn.text): math.nan,
        }
    )
    reranker_verifier = ClaimVerifier(reranker=reranker, entailment_threshold=0.0)
    negated_report = reranker_verifier.verify(
        "Scaled dot-product attention never divides queries and keys [C1].",
        [chunk_attention],
    )
    assert reranker.calls[0][0] == negated_claim
    assert negated_report.claims[0].supported is False
    assert negated_report.claims[0].entailment_score == pytest.approx(-3.2)
    assert negated_report.citation_precision == pytest.approx(0.0)

    main_thread = threading.get_ident()
    async_report = await reranker_verifier.verify_async(
        "Transformers avoid recurrence [C1]. Non-finite claim [C2].",
        [chunk_attention, chunk_cnn],
    )
    assert reranker.thread_ids[-1] != main_thread
    assert async_report.claims[0].supported is True
    assert async_report.claims[0].entailment_score == pytest.approx(2.8)
    assert async_report.claims[1].supported is False
    assert async_report.claims[1].entailment_score is None
    assert async_report.citation_precision == pytest.approx(0.5)
    assert async_report.citation_coverage == pytest.approx(0.5)
    assert async_report.unsupported_claim_rate == pytest.approx(0.5)


def test_sentence_splitting_preserves_abbreviations_decimals_and_skips_headers() -> None:
    text = (
        "## Findings\n"
        "---\n"
        "Summary:\n"
        "1. Vaswani et al. achieved a BLEU gain of 0.95 (e.g., on WMT14) [C1].\n"
        "- RAG, i.e. retrieval-augmented generation, adds memory. [C2]\n"
        "See Fig. 2 and Sec. 3.2 for plots [C1]; ablation uses 4.5 layers [C2].\n"
        "A. Vaswani introduced Transformers [C1].\n"
        "Ashish A. Vaswani proposed Transformers [C1].\n"
        "BERT OUTPERFORMS RNN [C1]."
    )
    claims = split_into_claims(text)
    assert claims == [
        "Vaswani et al. achieved a BLEU gain of 0.95 (e.g., on WMT14) [C1].",
        "RAG, i.e. retrieval-augmented generation, adds memory. [C2]",
        "See Fig. 2 and Sec. 3.2 for plots [C1]",
        "ablation uses 4.5 layers [C2].",
        "A. Vaswani introduced Transformers [C1].",
        "Ashish A. Vaswani proposed Transformers [C1].",
        "BERT OUTPERFORMS RNN [C1].",
    ]

    empty_report = ClaimVerifier().verify("## Heading\n---\n\n", [])
    assert empty_report.abstained is False
    assert empty_report.claims == []
    assert empty_report.citation_precision is None
    assert empty_report.citation_coverage is None
    assert empty_report.citation_recall is None
    assert empty_report.unsupported_claim_rate is None


def test_abstention_detection_and_abstention_accuracy() -> None:
    chunk = make_chunk(
        "1706.03762:p3:c0",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    verifier = ClaimVerifier()

    exact_abstain = verifier.verify(ABSTENTION_PHRASE, [chunk], is_unanswerable=True)
    assert exact_abstain.abstained is True
    assert exact_abstain.claims == []
    assert exact_abstain.citations == []
    assert exact_abstain.citation_precision is None
    assert exact_abstain.citation_coverage is None
    assert exact_abstain.citation_recall is None
    assert exact_abstain.unsupported_claim_rate is None

    natural_abstain = verifier.verify(
        "I cannot answer this question based on the provided sources.",
        [chunk],
        expected_paper_ids=["1706.03762"],
        is_unanswerable=False,
    )
    assert natural_abstain.abstained is True
    assert natural_abstain.citation_recall is None

    nuanced = verifier.verify(
        "The authors note insufficient evidence for hypothesis B [C1], "
        "while scaled dot-product attention divides queries and keys [C1].",
        [chunk],
    )
    assert nuanced.abstained is False
    assert len(nuanced.claims) == 1

    assert score_abstention_accuracy(abstained=True, is_unanswerable=True) == 1.0
    assert score_abstention_accuracy(abstained=False, is_unanswerable=False) == 1.0
    assert score_abstention_accuracy(abstained=True, is_unanswerable=False) == 0.0
    assert score_abstention_accuracy(abstained=False, is_unanswerable=True) == 0.0


def test_citation_recall_and_multi_hop_accuracy() -> None:
    chunk_a = make_chunk(
        "1706.03762:p3:c0",
        paper_id="uuid-attn",
        arxiv_id="1706.03762",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
        rank=1,
    )
    chunk_b = make_chunk(
        "2005.11401:p2:c1",
        paper_id="uuid-rag",
        arxiv_id="2005.11401",
        title="Retrieval-Augmented Generation",
        text="RAG combines parametric and non-parametric memory for generation.",
        rank=2,
    )
    verifier = ClaimVerifier()

    single_hop = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1].",
        [chunk_a, chunk_b],
        expected_paper_ids=["1706.03762"],
    )
    assert single_hop.citation_recall == pytest.approx(1.0)
    assert score_multi_hop_accuracy(single_hop, ["1706.03762"]) is None
    assert score_multi_hop_accuracy(single_hop, []) is None

    full_multi = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1]. "
        "RAG combines parametric and non-parametric memory [C2].",
        [chunk_a, chunk_b],
        expected_paper_ids=["uuid-attn", "uuid-rag"],
    )
    assert full_multi.citation_recall == pytest.approx(1.0)
    assert score_multi_hop_accuracy(full_multi, ["uuid-attn", "uuid-rag"]) == 1.0
    assert (
        score_multi_hop_accuracy(full_multi, ["uuid-attn", "uuid-rag"], answer_correct=True) == 1.0
    )
    assert (
        score_multi_hop_accuracy(full_multi, ["uuid-attn", "uuid-rag"], answer_correct=False) == 0.0
    )

    partial_multi = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1].",
        [chunk_a, chunk_b],
        expected_paper_ids=["1706.03762", "2005.11401"],
    )
    assert partial_multi.citation_recall == pytest.approx(0.5)
    assert score_multi_hop_accuracy(partial_multi, ["1706.03762", "2005.11401"]) == 0.0

    mixed_claim_text = "Attention divides queries and RAG uses memory."
    partial_reranker = FakeReranker(
        scores_by_pair={
            (mixed_claim_text, chunk_a.text): 2.0,
            (mixed_claim_text, chunk_b.text): -1.5,
        }
    )
    partial_entailment = ClaimVerifier(reranker=partial_reranker).verify(
        "Attention divides queries and RAG uses memory [C1][C2].",
        [chunk_a, chunk_b],
        expected_paper_ids=["1706.03762", "2005.11401"],
    )
    assert partial_entailment.claims[0].supported is True
    assert partial_entailment.citation_precision == pytest.approx(0.5)
    assert partial_entailment.citation_recall == pytest.approx(0.5)
    assert score_multi_hop_accuracy(partial_entailment, ["1706.03762", "2005.11401"]) == 0.0

    unevaluated_partial_entailment = ClaimVerifier(reranker=partial_reranker).verify(
        "Attention divides queries and RAG uses memory [C1][C2].",
        [chunk_a, chunk_b],
        expected_paper_ids=None,
    )
    assert unevaluated_partial_entailment.citation_recall is None
    assert (
        score_multi_hop_accuracy(unevaluated_partial_entailment, ["1706.03762", "2005.11401"])
        is None
    )

    unevaluated_single_claims = verifier.verify(
        "Scaled dot-product attention divides queries and keys [C1]. "
        "RAG combines parametric and non-parametric memory [C2].",
        [chunk_a, chunk_b],
        expected_paper_ids=None,
    )
    assert unevaluated_single_claims.citation_recall is None
    assert score_multi_hop_accuracy(unevaluated_single_claims, ["1706.03762", "2005.11401"]) == 1.0

    abstained = CitationVerificationReport(
        claims=[],
        citations=[],
        citation_precision=None,
        citation_coverage=None,
        citation_recall=None,
        unsupported_claim_rate=None,
        abstained=True,
    )
    assert score_multi_hop_accuracy(abstained, ["1706.03762", "2005.11401"]) == 0.0


async def test_query_endpoint_and_stream_return_verification_report() -> None:
    chunk = make_chunk(
        "1706.03762:p3:c0",
        paper_id="paper-1",
        arxiv_id="1706.03762",
        text="Scaled dot-product attention divides queries and keys by sqrt(d_k).",
    )
    retriever = FakeRetriever(
        RetrievalResult(
            chunks=[chunk],
            stage_latencies_ms={
                "query_embedding": 1.0,
                "bm25": 1.0,
                "vector": 1.0,
                "fusion": 0.5,
                "rerank": 1.5,
            },
            cache_hit=False,
            applied_filters={},
            rewritten_query="attention",
        )
    )
    llm_client = FakeLLMClient(
        response=LLMResponse(
            text="Scaled dot-product attention divides queries and keys [C1][C99].",
            input_tokens=40,
            output_tokens=12,
            ttft_ms=None,
            generation_ms=15.0,
            model="Qwen/Qwen2.5-7B-Instruct",
            provider="huggingface",
        ),
        stream_deltas=[
            (0.01, "Scaled dot-product attention "),
            (0.01, "divides queries and keys [C1]."),
        ],
    )
    service = RAGGenerationService(
        retriever=retriever,
        llm_client=llm_client,
        claim_verifier=ClaimVerifier(),
    )
    app = FastAPI()
    app.include_router(query_router)
    app.dependency_overrides[get_rag_generation_service] = lambda: service

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as api:
        json_resp = await api.post("/api/v1/query/", json={"query": "attention"})
        stream_resp = await api.post("/api/v1/query/stream", json={"query": "attention"})

    assert json_resp.status_code == 200
    body = json_resp.json()
    verification = body["verification"]
    assert verification is not None
    assert verification["abstained"] is False
    assert verification["citation_precision"] == pytest.approx(0.5)
    assert verification["citation_coverage"] == pytest.approx(1.0)
    assert verification["unsupported_claim_rate"] == pytest.approx(0.0)
    assert verification["citation_recall"] is None
    assert verification["claims"][0]["cited_markers"] == ["[C1]"]
    assert verification["claims"][0]["invalid_markers"] == ["[C99]"]
    assert verification["citations"][0]["paper_id"] == "paper-1"

    assert stream_resp.status_code == 200
    events = parse_sse_events(stream_resp.text)
    done = [payload for name, payload in events if name == "done"][0]
    assert done["verification"] is not None
    assert done["verification"]["abstained"] is False
    assert done["verification"]["citation_precision"] == pytest.approx(1.0)
    assert done["verification"]["citation_coverage"] == pytest.approx(1.0)
    assert done["verification"]["unsupported_claim_rate"] == pytest.approx(0.0)

    empty_service = RAGGenerationService(
        retriever=FakeRetriever(
            RetrievalResult(
                chunks=[],
                stage_latencies_ms={
                    "query_embedding": 0.5,
                    "bm25": 0.5,
                    "vector": 0.5,
                    "fusion": 0.0,
                    "rerank": 0.0,
                },
                cache_hit=False,
                applied_filters={},
                rewritten_query="unknown",
            )
        ),
        llm_client=llm_client,
    )
    empty_app = FastAPI()
    empty_app.include_router(query_router)
    empty_app.dependency_overrides[get_rag_generation_service] = lambda: empty_service
    async with AsyncClient(transport=ASGITransport(app=empty_app), base_url="http://test") as api:
        empty_resp = await api.post("/api/v1/query/", json={"query": "unknown"})
    assert empty_resp.status_code == 200
    empty_verif = empty_resp.json()["verification"]
    assert empty_verif is not None
    assert empty_verif["abstained"] is True
    assert empty_verif["claims"] == []
    assert empty_verif["citations"] == []
    assert empty_verif["citation_precision"] is None
    assert empty_verif["citation_coverage"] is None
    assert empty_verif["unsupported_claim_rate"] is None
