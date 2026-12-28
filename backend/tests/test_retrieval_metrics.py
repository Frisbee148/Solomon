import json
import math
import re
from pathlib import Path

import pymupdf
import pytest
from scripts.build_eval_dataset import (
    CATEGORY_TARGETS,
    CURATED_SPECS,
    IndexedChunkRecord,
    IndexedPaperRecord,
    _best_chunk_for_keywords,
    _keyword_score,
    build_and_save_dataset,
    build_dataset_from_records,
)
from scripts.build_eval_dataset import main as build_eval_main
from scripts.ingest_corpus import (
    DEFAULT_ARXIV_IDS,
    run_corpus_ingestion,
    select_arxiv_ids,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk, Paper
from app.evaluation.dataset import (
    EvalCategory,
    EvalDatasetLoader,
    EvalSample,
    LabelStatus,
    MalformedEvalSampleError,
    normalize_question,
)
from app.evaluation.retrieval_metrics import DEFAULT_KS, RetrievalMetricSuite
from app.ingestion.arxiv_client import ArxivPaperMeta, normalize_arxiv_id


def _make_pdf_bytes(lines: list[str]) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=11)
        y += 18
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _make_vector(seed: float, dim: int = 384) -> list[float]:
    values = [0.0] * dim
    idx = int(abs(seed)) % dim
    values[idx] = 1.0
    return values


class _FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [_make_vector(float(index)) for index in range(len(texts))]


class _FakeArxivClient:
    def __init__(self, metadata: list[ArxivPaperMeta], pdfs: dict[str, bytes]) -> None:
        self._metadata = {meta.arxiv_id: meta for meta in metadata}
        self._pdfs = pdfs

    async def fetch_metadata(self, arxiv_ids: list[str]) -> list[ArxivPaperMeta]:
        return [self._metadata[item] for item in arxiv_ids if item in self._metadata]

    async def download_pdf(self, arxiv_id: str) -> bytes:
        return self._pdfs[arxiv_id]


def _sample(
    *,
    sample_id: str,
    question: str,
    expected_answer: str = "Expected grounded answer.",
    relevant_paper_ids: list[str] | None = None,
    relevant_passage_ids: list[str] | None = None,
    relevant_pages: list[int] | None = None,
    category: EvalCategory = EvalCategory.SINGLE_PAPER_FACTUAL,
    split: str = "dev",
    label_status: LabelStatus = LabelStatus.CURATED_VERIFIED,
    dataset_version: str = "v1",
) -> EvalSample:
    return EvalSample(
        sample_id=sample_id,
        question=question,
        expected_answer=expected_answer,
        relevant_paper_ids=(
            ["1706.03762"] if relevant_paper_ids is None else relevant_paper_ids
        ),
        relevant_passage_ids=(
            ["1706.03762:p1:c0"] if relevant_passage_ids is None else relevant_passage_ids
        ),
        relevant_pages=[1] if relevant_pages is None else relevant_pages,
        category=category,
        split=split,
        label_status=label_status,
        dataset_version=dataset_version,
    )


def test_evaluate_query_matches_hand_computed_reference() -> None:
    retrieved = ["d1", "d2", "d3", "d4", "d5"]
    relevant = {"d2", "d5"}

    metrics = RetrievalMetricSuite.evaluate_query(retrieved, relevant, ks=(1, 2, 5, 10))

    expected_idcg_2 = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg_2 = (1.0 / math.log2(3)) / expected_idcg_2
    expected_ndcg_5 = (1.0 / math.log2(3) + 1.0 / math.log2(6)) / expected_idcg_2

    assert metrics["precision@1"] == pytest.approx(0.0)
    assert metrics["recall@1"] == pytest.approx(0.0)
    assert metrics["hit_rate@1"] == pytest.approx(0.0)
    assert metrics["mrr@1"] == pytest.approx(0.0)
    assert metrics["ndcg@1"] == pytest.approx(0.0)
    assert metrics["map@1"] == pytest.approx(0.0)

    assert metrics["precision@2"] == pytest.approx(0.5)
    assert metrics["recall@2"] == pytest.approx(0.5)
    assert metrics["hit_rate@2"] == pytest.approx(1.0)
    assert metrics["mrr@2"] == pytest.approx(0.5)
    assert metrics["ndcg@2"] == pytest.approx(expected_ndcg_2)
    assert metrics["map@2"] == pytest.approx(0.25)

    assert metrics["precision@5"] == pytest.approx(0.4)
    assert metrics["recall@5"] == pytest.approx(1.0)
    assert metrics["hit_rate@5"] == pytest.approx(1.0)
    assert metrics["mrr@5"] == pytest.approx(0.5)
    assert metrics["ndcg@5"] == pytest.approx(expected_ndcg_5)
    assert metrics["map@5"] == pytest.approx(0.45)

    assert metrics["precision@10"] == pytest.approx(0.2)
    assert metrics["recall@10"] == pytest.approx(1.0)
    assert metrics["hit_rate@10"] == pytest.approx(1.0)
    assert metrics["mrr@10"] == pytest.approx(0.5)
    assert metrics["ndcg@10"] == pytest.approx(expected_ndcg_5)
    assert metrics["map@10"] == pytest.approx(0.45)


def test_evaluate_query_empty_retrieved_and_empty_relevant_aggregation() -> None:
    empty_retrieved = RetrievalMetricSuite.evaluate_query([], {"d1", "d2"})
    assert DEFAULT_KS == (5, 10, 20, 50)
    for k in DEFAULT_KS:
        for name in ("precision", "recall", "hit_rate", "mrr", "ndcg", "map"):
            assert empty_retrieved[f"{name}@{k}"] == 0.0

    empty_relevant = RetrievalMetricSuite.evaluate_query(["d1", "d2"], set())
    for k in DEFAULT_KS:
        for name in ("precision", "recall", "hit_rate", "mrr", "ndcg", "map"):
            assert empty_relevant[f"{name}@{k}"] is None

    answered = RetrievalMetricSuite.evaluate_query(["d1", "d2"], {"d2"})
    aggregated = RetrievalMetricSuite.aggregate([answered, empty_relevant])
    assert aggregated["precision@5"] == pytest.approx(0.2)
    assert aggregated["recall@5"] == pytest.approx(1.0)
    assert aggregated["hit_rate@5"] == pytest.approx(1.0)
    assert aggregated["mrr@5"] == pytest.approx(0.5)
    assert aggregated["map@5"] == pytest.approx(0.5)
    assert aggregated["ndcg@5"] == pytest.approx(1.0 / math.log2(3))

    only_unanswerable = RetrievalMetricSuite.aggregate([empty_relevant])
    for value in only_unanswerable.values():
        assert value is None

    assert RetrievalMetricSuite.aggregate([]) == {}

    with pytest.raises(ValueError, match="positive"):
        RetrievalMetricSuite.evaluate_query(["d1"], {"d1"}, ks=(0,))


def test_evaluate_query_deduplicates_preserving_first_rank() -> None:
    retrieved = ["d1", "d2", "d2", "d3", "d5"]
    relevant = {"d2", "d5"}

    metrics = RetrievalMetricSuite.evaluate_query(retrieved, relevant, ks=(5,))
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    expected_ndcg = (1.0 / math.log2(3) + 1.0 / math.log2(5)) / expected_idcg

    assert metrics["precision@5"] == pytest.approx(0.4)
    assert metrics["recall@5"] == pytest.approx(1.0)
    assert metrics["hit_rate@5"] == pytest.approx(1.0)
    assert metrics["mrr@5"] == pytest.approx(0.5)
    assert metrics["map@5"] == pytest.approx(0.5)
    assert metrics["ndcg@5"] == pytest.approx(expected_ndcg)


def test_eval_dataset_loader_strict_validation(tmp_path: Path) -> None:
    assert len(list(EvalCategory)) == 11
    assert {item.value for item in LabelStatus} == {
        "curated_verified",
        "unverified_generated",
        "human_verified",
    }

    loader = EvalDatasetLoader(tmp_path)
    version_dir = tmp_path / "v1"
    version_dir.mkdir(parents=True)

    (version_dir / "dev.jsonl").write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(MalformedEvalSampleError):
        loader.load("v1", "dev")

    valid_payload = _sample(sample_id="s1", question="What is attention?").model_dump(mode="json")

    invalid_cases: list[dict[str, object]] = [
        {k: v for k, v in valid_payload.items() if k != "expected_answer"},
        {**valid_payload, "unexpected_field": 123},
        {**valid_payload, "category": "unknown_category"},
        {**valid_payload, "split": "validation"},
        {**valid_payload, "label_status": "silver"},
        {**valid_payload, "relevant_paper_ids": []},
        {**valid_payload, "relevant_passage_ids": []},
        {**valid_payload, "relevant_pages": [0]},
        {**valid_payload, "relevant_pages": [True]},
        {**valid_payload, "relevant_pages": [False]},
        {**valid_payload, "split": "test"},
        {**valid_payload, "dataset_version": "v2"},
    ]

    for payload in invalid_cases:
        (version_dir / "dev.jsonl").write_text(json.dumps(payload) + "\n", encoding="utf-8")
        with pytest.raises(MalformedEvalSampleError):
            loader.load("v1", "dev")

    dup_lines = json.dumps(valid_payload) + "\n" + json.dumps(valid_payload) + "\n"
    (version_dir / "dev.jsonl").write_text(dup_lines, encoding="utf-8")
    with pytest.raises(MalformedEvalSampleError):
        loader.load("v1", "dev")

    with pytest.raises(MalformedEvalSampleError):
        loader.load("../escape", "dev")

    with pytest.raises(MalformedEvalSampleError):
        loader.load("v1", "val")

    unanswerable = _sample(
        sample_id="u1",
        question="What is the Martian rainfall rate?",
        relevant_paper_ids=[],
        relevant_passage_ids=[],
        relevant_pages=[],
        category=EvalCategory.UNANSWERABLE,
        split="dev",
        dataset_version="v2",
    )
    ambiguous = _sample(
        sample_id="a1",
        question="Which model is best?",
        relevant_paper_ids=[],
        relevant_passage_ids=[],
        relevant_pages=[],
        category=EvalCategory.AMBIGUOUS,
        split="test",
        dataset_version="v2",
    )
    loader.save_dataset("v2", [unanswerable], [ambiguous])
    loaded_dev, loaded_test = loader.load_all("v2")
    assert len(loaded_dev) == 1
    assert len(loaded_test) == 1

    overlap_id_dir = tmp_path / "v3"
    overlap_id_dir.mkdir(parents=True)
    dev_item = _sample(
        sample_id="shared-id", question="Question A?", split="dev", dataset_version="v3"
    )
    test_item = _sample(
        sample_id="shared-id", question="Question B?", split="test", dataset_version="v3"
    )
    with pytest.raises(MalformedEvalSampleError):
        loader.save_dataset("v3", [dev_item], [test_item])
    (overlap_id_dir / "dev.jsonl").write_text(dev_item.model_dump_json() + "\n", encoding="utf-8")
    (overlap_id_dir / "test.jsonl").write_text(
        test_item.model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(MalformedEvalSampleError):
        loader.load_all("v3")

    overlap_q_dir = tmp_path / "v4"
    overlap_q_dir.mkdir(parents=True)
    dev_q = _sample(
        sample_id="d-1", question="What is LoRA?", split="dev", dataset_version="v4"
    )
    test_q = _sample(
        sample_id="t-1", question="  what   is lora  ", split="test", dataset_version="v4"
    )
    with pytest.raises(MalformedEvalSampleError):
        loader.save_dataset("v4", [dev_q], [test_q])
    (overlap_q_dir / "dev.jsonl").write_text(dev_q.model_dump_json() + "\n", encoding="utf-8")
    (overlap_q_dir / "test.jsonl").write_text(test_q.model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(MalformedEvalSampleError):
        loader.load_all("v4")


def test_eval_dataset_save_and_promote_samples(tmp_path: Path) -> None:
    loader = EvalDatasetLoader(tmp_path)
    dev_samples = [
        _sample(
            sample_id="d-1",
            question="How does scaled dot-product attention work?",
            split="dev",
            label_status=LabelStatus.CURATED_VERIFIED,
        )
    ]
    test_samples = [
        _sample(
            sample_id="t-1",
            question="What is the role of multi-head attention?",
            split="test",
            label_status=LabelStatus.UNVERIFIED_GENERATED,
        )
    ]

    version_dir = loader.save_dataset(
        "v1",
        dev_samples,
        test_samples,
        metadata={"source": "unit-test"},
    )
    manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_version"] == "v1"
    assert manifest["total_samples"] == 2
    assert manifest["split_counts"] == {"dev": 1, "test": 1}
    assert manifest["label_status_counts"]["unverified_generated"] == 1
    assert manifest["metadata"] == {"source": "unit-test"}

    promoted = loader.promote_samples("v1", ["t-1"], LabelStatus.HUMAN_VERIFIED)
    assert promoted == 1

    _, reloaded_test = loader.load_all("v1")
    assert reloaded_test[0].label_status == LabelStatus.HUMAN_VERIFIED
    updated_manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    assert updated_manifest["label_status_counts"]["human_verified"] == 1
    assert updated_manifest["label_status_counts"]["unverified_generated"] == 0
    assert updated_manifest["metadata"] == {"source": "unit-test"}

    with pytest.raises(MalformedEvalSampleError):
        loader.promote_samples("v1", ["missing-id"])


async def test_ingest_corpus_script_ingests_via_pipeline(db_session: AsyncSession) -> None:
    assert len(DEFAULT_ARXIV_IDS) == 26
    assert len({normalize_arxiv_id(item) for item in DEFAULT_ARXIV_IDS}) == 26
    assert select_arxiv_ids(limit=2) == list(DEFAULT_ARXIV_IDS[:2])

    with pytest.raises(ValueError, match="positive"):
        select_arxiv_ids(limit=0)

    target_ids = select_arxiv_ids(limit=2)
    metas = [
        ArxivPaperMeta(
            arxiv_id=target_ids[0],
            title="Attention Is All You Need",
            abstract="Transformer replaces recurrence with self-attention.",
            authors=["A. Vaswani"],
            categories=["cs.CL"],
            published_at=None,
            pdf_url=f"https://arxiv.org/pdf/{target_ids[0]}.pdf",
        ),
        ArxivPaperMeta(
            arxiv_id=target_ids[1],
            title="BERT Pre-training",
            abstract="Masked language modeling enables bidirectional representations.",
            authors=["J. Devlin"],
            categories=["cs.CL"],
            published_at=None,
            pdf_url=f"https://arxiv.org/pdf/{target_ids[1]}.pdf",
        ),
    ]
    pdfs = {
        target_ids[0]: _make_pdf_bytes(
            [
                "1 Introduction",
                "The Transformer relies entirely on self-attention replacing recurrence.",
            ]
        ),
        target_ids[1]: _make_pdf_bytes(
            [
                "1 Introduction",
                "BERT uses masked language modeling for deep bidirectional representations.",
            ]
        ),
    }

    job = await run_corpus_ingestion(
        db_session,
        _FakeEmbedder(),
        _FakeArxivClient(metas, pdfs),
        limit=2,
    )
    assert job.status == "completed"
    assert job.processed_count == 2
    assert job.failed_count == 0

    rows = (
        await db_session.execute(select(Paper).where(Paper.arxiv_id.in_(target_ids)))
    ).scalars().all()
    assert len(rows) == 2
    for row in rows:
        assert row.ingestion_status == "indexed"
        chunks = (
            await db_session.execute(select(Chunk).where(Chunk.paper_id == row.id))
        ).scalars().all()
        assert len(chunks) >= 1


async def test_build_eval_dataset_generates_240_disjoint_samples(
    db_session: AsyncSession,
    tmp_path: Path,
) -> None:
    paper_specs = [
        (
            "1706.03762",
            "Attention Is All You Need",
            "Transformer sequence transduction architecture with self-attention.",
            [
                (
                    "1 Introduction",
                    1,
                    "The Transformer relies entirely on self-attention and removes recurrence.",
                ),
                (
                    "3.2 Attention",
                    4,
                    "Scaled dot-product attention uses softmax over QK^T divided by sqrt(d_k).",
                ),
                (
                    "5 Results",
                    8,
                    "Encoder-decoder Transformer achieves 28.4 BLEU on WMT14 English-German.",
                ),
            ],
        ),
        (
            "1810.04805",
            "BERT: Pre-training of Deep Bidirectional Transformers",
            "Bidirectional encoder representations from Transformers using masked LM.",
            [
                (
                    "1 Introduction",
                    1,
                    "BERT uses masked language modeling for deep bidirectional encoder training.",
                ),
                (
                    "3 Architecture",
                    3,
                    "BERT is an encoder-only transformer trained on BooksCorpus and Wikipedia.",
                ),
                (
                    "5 Limitations",
                    9,
                    "A key limitation is mismatch between pre-training masks and fine-tuning.",
                ),
            ],
        ),
        (
            "2005.11401",
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "Combines parametric seq2seq memory with non-parametric Wikipedia retrieval.",
            [
                (
                    "1 Introduction",
                    1,
                    "RAG combines parametric generation with non-parametric dense retrieval.",
                ),
                (
                    "2 Methods",
                    2,
                    "RAG uses DPR Wikipedia index with FAISS for Open-Domain QA benchmarks.",
                ),
                (
                    "4 Experiments",
                    5,
                    "Evaluated on Natural Questions and TriviaQA measuring factuality and EM.",
                ),
            ],
        ),
    ]

    valid_arxiv_ids: set[str] = set()
    valid_passage_ids: set[str] = set()
    for arxiv_id, title, abstract, chunk_defs in paper_specs:
        paper = Paper(
            arxiv_id=arxiv_id,
            title=title,
            abstract=abstract,
            authors=["Author A"],
            categories=["cs.CL"],
            content_hash=f"hash-{arxiv_id}",
            page_count=9,
            ingestion_status="indexed",
        )
        db_session.add(paper)
        await db_session.flush()
        valid_arxiv_ids.add(arxiv_id)
        for idx, (section, page_number, text) in enumerate(chunk_defs):
            passage_id = f"{arxiv_id}:p{page_number}:c{idx}"
            valid_passage_ids.add(passage_id)
            db_session.add(
                Chunk(
                    paper_id=paper.id,
                    passage_id=passage_id,
                    chunk_index=idx,
                    page_number=page_number,
                    section_title=section,
                    char_start=0,
                    char_end=len(text),
                    text=text,
                    token_count=len(text.split()),
                    embedding=_make_vector(float(idx)),
                    chunk_metadata={},
                )
            )
    await db_session.commit()

    await build_and_save_dataset(db_session, version="v1", output_dir=tmp_path)
    loader = EvalDatasetLoader(tmp_path)
    dev_samples, test_samples = loader.load_all("v1")

    assert len(dev_samples) == 80
    assert len(test_samples) == 160

    all_samples = dev_samples + test_samples
    dev_ids = {sample.sample_id for sample in dev_samples}
    test_ids = {sample.sample_id for sample in test_samples}
    assert dev_ids.isdisjoint(test_ids)

    dev_questions = {normalize_question(sample.question) for sample in dev_samples}
    test_questions = {normalize_question(sample.question) for sample in test_samples}
    assert len(dev_questions) == 80
    assert len(test_questions) == 160
    assert dev_questions.isdisjoint(test_questions)

    for category, (expected_dev, expected_test) in CATEGORY_TARGETS.items():
        assert sum(1 for item in dev_samples if item.category == category) == expected_dev
        assert sum(1 for item in test_samples if item.category == category) == expected_test

    statuses = {sample.label_status for sample in all_samples}
    assert LabelStatus.CURATED_VERIFIED in statuses
    assert LabelStatus.UNVERIFIED_GENERATED in statuses

    for sample in all_samples:
        if sample.category not in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}:
            assert sample.relevant_paper_ids
            assert sample.relevant_passage_ids
            assert set(sample.relevant_paper_ids).issubset(valid_arxiv_ids)
            assert set(sample.relevant_passage_ids).issubset(valid_passage_ids)
            assert all(page >= 1 for page in sample.relevant_pages)

    second_dir = tmp_path / "repeat"
    await build_and_save_dataset(db_session, version="v1", output_dir=second_dir)
    dev_repeat, test_repeat = EvalDatasetLoader(second_dir).load_all("v1")
    assert dev_repeat == dev_samples
    assert test_repeat == test_samples

    candidate = next(
        item.sample_id
        for item in all_samples
        if item.label_status == LabelStatus.UNVERIFIED_GENERATED
    )
    exit_code = build_eval_main(
        ["--version", "v1", "--output-dir", str(tmp_path), "--promote-ids", candidate]
    )
    assert exit_code == 0
    promoted_dev, promoted_test = loader.load_all("v1")
    promoted_map = {item.sample_id: item for item in promoted_dev + promoted_test}
    assert promoted_map[candidate].label_status == LabelStatus.HUMAN_VERIFIED

    with pytest.raises(FileExistsError):
        await build_and_save_dataset(db_session, version="v1", output_dir=tmp_path)

    reloaded_dev, reloaded_test = loader.load_all("v1")
    reloaded_map = {item.sample_id: item for item in reloaded_dev + reloaded_test}
    assert reloaded_map[candidate].label_status == LabelStatus.HUMAN_VERIFIED

    await build_and_save_dataset(db_session, version="v1", output_dir=tmp_path, overwrite=True)

    arxiv_id_pattern = re.compile(r"\b\d{4}\.\d{4,5}\b")
    page_ref_pattern = re.compile(r"\b(?:page\s+\d+|p\.\s*\d+)\b", re.IGNORECASE)
    raw_sections = {section for _, _, _, defs in paper_specs for section, _, _ in defs}

    generated_grounded = [
        sample
        for sample in all_samples
        if sample.label_status == LabelStatus.UNVERIFIED_GENERATED
        and sample.category not in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}
    ]
    assert generated_grounded
    for sample in generated_grounded:
        assert not arxiv_id_pattern.search(sample.question), sample.question
        assert not page_ref_pattern.search(sample.question), sample.question
        for passage_id in valid_passage_ids:
            assert passage_id not in sample.question, sample.question
        for section in raw_sections:
            assert f"'{section}'" not in sample.question, sample.question
            assert section.lower() not in sample.question.lower(), sample.question

    all_grounded = [
        sample
        for sample in all_samples
        if sample.category not in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}
    ]
    explicit_id_count = sum(
        1 for sample in all_grounded if arxiv_id_pattern.search(sample.question)
    )
    assert explicit_id_count / len(all_grounded) <= 0.15

    curated_grounded = [
        spec
        for spec in CURATED_SPECS
        if spec.category not in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}
    ]
    curated_explicit_ids = sum(
        1 for spec in curated_grounded if arxiv_id_pattern.search(spec.question)
    )
    assert curated_explicit_ids / len(curated_grounded) <= 0.15


def test_keyword_matching_uses_word_boundaries_and_requires_multiple_keywords() -> None:
    generic_chunk = IndexedChunkRecord(
        passage_id="1706.03762:p1:c0",
        chunk_index=0,
        page_number=1,
        section_title="Overview",
        text="The transformer introduces an optimization method.",
    )
    assert _keyword_score(generic_chunk, ("io",)) == 0
    assert _keyword_score(generic_chunk, ("attention", "transformer", "recurrence")) == 1

    transformer_paper = IndexedPaperRecord(
        arxiv_id="1706.03762",
        title="Attention Is All You Need",
        abstract="Sequence transduction model.",
        chunks=(generic_chunk,),
    )
    other_paper = IndexedPaperRecord(
        arxiv_id="1810.04805",
        title="BERT",
        abstract="Bidirectional encoder model.",
        chunks=(
            IndexedChunkRecord(
                passage_id="1810.04805:p1:c0",
                chunk_index=0,
                page_number=1,
                section_title="Overview",
                text="A generic encoder baseline for text tasks.",
            ),
        ),
    )

    assert (
        _best_chunk_for_keywords(
            transformer_paper,
            ("attention", "transformer", "recurrence"),
            require_match=True,
        )
        is None
    )

    dev_samples, test_samples, _ = build_dataset_from_records([transformer_paper, other_paper])
    curated_grounded_matches = [
        sample
        for sample in dev_samples + test_samples
        if sample.label_status == LabelStatus.CURATED_VERIFIED
        and sample.category not in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}
    ]
    assert curated_grounded_matches == []

    grounded_chunk = IndexedChunkRecord(
        passage_id="1706.03762:p1:c0",
        chunk_index=0,
        page_number=1,
        section_title="Overview",
        text="The transformer relies on self-attention without IO bottlenecks.",
    )
    assert _keyword_score(grounded_chunk, ("io",)) == 1
    assert _keyword_score(grounded_chunk, ("attention", "transformer", "recurrence")) == 2
    assert (
        _best_chunk_for_keywords(
            IndexedPaperRecord(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                abstract="Sequence transduction model.",
                chunks=(grounded_chunk,),
            ),
            ("attention", "transformer", "recurrence"),
            require_match=True,
        )
        == grounded_chunk
    )
