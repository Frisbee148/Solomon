import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Chunk, Paper
from app.db.session import DatabaseManager
from app.evaluation.dataset import (
    EvalCategory,
    EvalDatasetLoader,
    EvalSample,
    LabelStatus,
    normalize_question,
)

CATEGORY_TARGETS: dict[EvalCategory, tuple[int, int]] = {
    EvalCategory.SINGLE_PAPER_FACTUAL: (8, 16),
    EvalCategory.METHODOLOGY_EXTRACTION: (8, 16),
    EvalCategory.ARCHITECTURE_COMPARISON: (7, 15),
    EvalCategory.DATASET_COMPARISON: (7, 14),
    EvalCategory.RESULT_COMPARISON: (7, 15),
    EvalCategory.MULTI_PAPER_REASONING: (7, 14),
    EvalCategory.MULTI_HOP: (7, 14),
    EvalCategory.TABLE_EQUATION: (7, 14),
    EvalCategory.RESEARCH_LIMITATION: (7, 14),
    EvalCategory.UNANSWERABLE: (8, 14),
    EvalCategory.AMBIGUOUS: (7, 14),
}

_CATEGORY_SLUGS: dict[EvalCategory, str] = {
    EvalCategory.SINGLE_PAPER_FACTUAL: "fact",
    EvalCategory.METHODOLOGY_EXTRACTION: "meth",
    EvalCategory.ARCHITECTURE_COMPARISON: "arch",
    EvalCategory.DATASET_COMPARISON: "data",
    EvalCategory.RESULT_COMPARISON: "res",
    EvalCategory.MULTI_PAPER_REASONING: "mpr",
    EvalCategory.MULTI_HOP: "mhop",
    EvalCategory.TABLE_EQUATION: "teq",
    EvalCategory.RESEARCH_LIMITATION: "lim",
    EvalCategory.UNANSWERABLE: "unans",
    EvalCategory.AMBIGUOUS: "ambig",
}

_SINGLE_CATEGORIES: frozenset[EvalCategory] = frozenset(
    {
        EvalCategory.SINGLE_PAPER_FACTUAL,
        EvalCategory.METHODOLOGY_EXTRACTION,
        EvalCategory.TABLE_EQUATION,
        EvalCategory.RESEARCH_LIMITATION,
    }
)

_MULTI_CATEGORIES: frozenset[EvalCategory] = frozenset(
    {
        EvalCategory.ARCHITECTURE_COMPARISON,
        EvalCategory.DATASET_COMPARISON,
        EvalCategory.RESULT_COMPARISON,
        EvalCategory.MULTI_PAPER_REASONING,
        EvalCategory.MULTI_HOP,
    }
)

_CATEGORY_KEYWORDS: dict[EvalCategory, tuple[str, ...]] = {
    EvalCategory.SINGLE_PAPER_FACTUAL: ("propose", "introduce", "present", "model", "achieve"),
    EvalCategory.METHODOLOGY_EXTRACTION: (
        "method",
        "approach",
        "algorithm",
        "train",
        "objective",
        "pipeline",
    ),
    EvalCategory.ARCHITECTURE_COMPARISON: (
        "architecture",
        "encoder",
        "decoder",
        "layer",
        "attention",
        "block",
    ),
    EvalCategory.DATASET_COMPARISON: (
        "dataset",
        "benchmark",
        "corpus",
        "wikipedia",
        "evaluation",
        "squad",
    ),
    EvalCategory.RESULT_COMPARISON: (
        "result",
        "bleu",
        "accuracy",
        "score",
        "outperform",
        "latency",
        "throughput",
    ),
    EvalCategory.MULTI_PAPER_REASONING: (
        "improve",
        "combine",
        "trade-off",
        "retrieval",
        "generation",
        "scaling",
    ),
    EvalCategory.MULTI_HOP: (
        "index",
        "base",
        "loss",
        "objective",
        "backbone",
        "retriever",
    ),
    EvalCategory.TABLE_EQUATION: (
        "table",
        "equation",
        "sqrt",
        "softmax",
        "=",
        "formula",
        "perplexity",
        "bleu",
    ),
    EvalCategory.RESEARCH_LIMITATION: (
        "limitation",
        "future work",
        "challenge",
        "drawback",
        "bias",
        "failure",
        "mismatch",
    ),
}

_UNANSWERABLE_EXPECTED = (
    "Insufficient evidence in the indexed arXiv corpus to answer this question; "
    "the system should abstain."
)
_AMBIGUOUS_EXPECTED = (
    "The query is underspecified and requires clarification of target paper, model, "
    "dataset, or evaluation metric before answering."
)


@dataclass(frozen=True)
class IndexedChunkRecord:
    passage_id: str
    chunk_index: int
    page_number: int
    section_title: str
    text: str


@dataclass(frozen=True)
class IndexedPaperRecord:
    arxiv_id: str
    title: str
    abstract: str
    chunks: tuple[IndexedChunkRecord, ...]


@dataclass(frozen=True)
class CuratedSpec:
    category: EvalCategory
    preferred_split: Literal["dev", "test"]
    question: str
    expected_answer: str
    arxiv_ids: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()


CURATED_SPECS: tuple[CuratedSpec, ...] = (
    CuratedSpec(
        category=EvalCategory.SINGLE_PAPER_FACTUAL,
        preferred_split="dev",
        arxiv_ids=("1706.03762",),
        keywords=("attention", "transformer", "recurrence"),
        question=(
            "In 'Attention Is All You Need' (1706.03762), what core sequence transduction "
            "mechanism replaces recurrence and convolutions?"
        ),
        expected_answer=(
            "The Transformer architecture relies entirely on self-attention mechanisms to "
            "draw global dependencies between input and output, replacing recurrence and "
            "convolutions."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.SINGLE_PAPER_FACTUAL,
        preferred_split="dev",
        arxiv_ids=("1810.04805",),
        keywords=("bidirectional", "masked", "bert"),
        question=(
            "In BERT (1810.04805), what pre-training objective enables deep bidirectional "
            "representations?"
        ),
        expected_answer=(
            "BERT uses masked language modeling (MLM) to pre-train deep bidirectional "
            "representations by jointly conditioning on left and right context."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.SINGLE_PAPER_FACTUAL,
        preferred_split="test",
        arxiv_ids=("2005.11401",),
        keywords=("parametric", "non-parametric", "retrieval"),
        question=(
            "In RAG (2005.11401), how does the model combine parametric and "
            "non-parametric memory?"
        ),
        expected_answer=(
            "RAG combines a pre-trained sequence-to-sequence parametric generator with a "
            "dense vector index of Wikipedia serving as non-parametric retrieval memory."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.SINGLE_PAPER_FACTUAL,
        preferred_split="test",
        arxiv_ids=("2106.09685",),
        keywords=("low-rank", "frozen", "adapter"),
        question=(
            "In LoRA (2106.09685), what matrices are injected into Transformer layers while "
            "keeping pre-trained weights frozen?"
        ),
        expected_answer=(
            "LoRA freezes the pre-trained model weights and injects trainable low-rank "
            "decomposition matrices into Transformer layers to reduce trainable parameters."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.METHODOLOGY_EXTRACTION,
        preferred_split="dev",
        arxiv_ids=("2004.04906",),
        keywords=("dual-encoder", "inner product", "negative"),
        question=(
            "What dual-encoder training methodology does DPR (2004.04906) use for dense "
            "passage retrieval?"
        ),
        expected_answer=(
            "DPR trains separate BERT-based question and passage encoders using inner-product "
            "similarity and contrastive loss with in-batch and hard negative passages."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.METHODOLOGY_EXTRACTION,
        preferred_split="dev",
        arxiv_ids=("2203.02155",),
        keywords=("rlhf", "reward", "ppo"),
        question=(
            "Describe the three-stage fine-tuning workflow used by InstructGPT (2203.02155) "
            "to align language models with human feedback."
        ),
        expected_answer=(
            "InstructGPT applies supervised fine-tuning on demonstrations, trains a reward "
            "model on human preference comparisons, and optimizes the policy with PPO."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.METHODOLOGY_EXTRACTION,
        preferred_split="test",
        arxiv_ids=("2305.18290",),
        keywords=("preference", "reward", "closed-form"),
        question=(
            "How does Direct Preference Optimization (2305.18290) eliminate explicit reward "
            "model fitting and reinforcement learning?"
        ),
        expected_answer=(
            "DPO reparameterizes the optimal KL-constrained policy reward in closed form so "
            "the language model policy is trained directly with a classification loss on "
            "preference pairs."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.METHODOLOGY_EXTRACTION,
        preferred_split="test",
        arxiv_ids=("2305.14314",),
        keywords=("nf4", "quantization", "paged"),
        question=(
            "Which quantization and memory-saving components does QLoRA (2305.14314) combine "
            "to fine-tune large language models?"
        ),
        expected_answer=(
            "QLoRA combines 4-bit NormalFloat (NF4) quantization, double quantization of "
            "quantization constants, and paged optimizers with LoRA adapters."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.ARCHITECTURE_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("1706.03762", "1810.04805"),
        keywords=("encoder", "decoder", "transformer"),
        question=(
            "How does the encoder-only architecture of BERT (1810.04805) differ from the "
            "encoder-decoder Transformer (1706.03762)?"
        ),
        expected_answer=(
            "BERT stacks bidirectional Transformer encoder layers without an autoregressive "
            "decoder, whereas the original Transformer pairs encoder and decoder stacks with "
            "cross-attention for sequence-to-sequence generation."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.ARCHITECTURE_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("2010.11929", "1706.03762"),
        keywords=("patch", "transformer", "attention"),
        question=(
            "Compare how Vision Transformer (2010.11929) tokenizes inputs versus the text "
            "Transformer (1706.03762)."
        ),
        expected_answer=(
            "Vision Transformer splits an image into fixed-size flattened patches with linear "
            "projections and position embeddings, whereas the text Transformer embeds subword "
            "tokens."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.ARCHITECTURE_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2401.04088", "2302.13971"),
        keywords=("expert", "router", "parameter"),
        question=(
            "Compare the Sparse Mixture-of-Experts routing in Mixtral (2401.04088) against "
            "the dense decoder architecture of LLaMA (2302.13971)."
        ),
        expected_answer=(
            "Mixtral routes each token to a subset of feed-forward expert networks per layer "
            "via a learned gating router, whereas LLaMA activates all dense parameters on "
            "every token."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.ARCHITECTURE_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2104.09864", "1706.03762"),
        keywords=("position", "rotary", "sinusoidal"),
        question=(
            "How does Rotary Position Embedding in RoFormer (2104.09864) differ from "
            "absolute sinusoidal encodings in Transformer (1706.03762)?"
        ),
        expected_answer=(
            "RoPE encodes relative position by rotating query and key vectors in attention, "
            "whereas the original Transformer adds absolute sinusoidal positional vectors to "
            "token embeddings."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.DATASET_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("2005.11401", "2004.04906"),
        keywords=("natural questions", "triviaqa", "wikipedia"),
        question=(
            "Compare the open-domain QA benchmarks and Wikipedia index setup evaluated in "
            "RAG (2005.11401) and DPR (2004.04906)."
        ),
        expected_answer=(
            "Both papers build a dense retrieval index over Wikipedia passages and evaluate "
            "open-domain QA datasets including Natural Questions and TriviaQA."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.DATASET_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("2005.14165", "1910.10683"),
        keywords=("dataset", "c4", "common crawl"),
        question=(
            "Compare the pre-training corpora used by GPT-3 (2005.14165) and T5 (1910.10683)."
        ),
        expected_answer=(
            "GPT-3 trains on a filtered mixture led by Common Crawl alongside WebText2, Books, "
            "and Wikipedia, while T5 introduces the Colossal Clean Crawled Corpus (C4)."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.DATASET_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2302.13971", "2307.09288"),
        keywords=("data", "token", "training"),
        question=(
            "Compare the pre-training data scale and corpus composition reported in LLaMA "
            "(2302.13971) and Llama 2 (2307.09288)."
        ),
        expected_answer=(
            "Llama 2 expands pre-training on a refreshed public data mix with substantially "
            "more tokens and longer context length than LLaMA."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.DATASET_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2203.15556", "2302.13971"),
        keywords=("token", "dataset", "scaling"),
        question=(
            "How do the training dataset token budgets compare between Chinchilla "
            "(2203.15556) and LLaMA (2302.13971)?"
        ),
        expected_answer=(
            "Chinchilla studies compute-optimal token scaling balancing parameters and tokens, "
            "while LLaMA intentionally over-trains smaller models on over a trillion tokens "
            "for cheaper inference."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESULT_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("2205.14135", "1706.03762"),
        keywords=("speedup", "memory", "attention"),
        question=(
            "Compare the runtime and memory efficiency gains of FlashAttention (2205.14135) "
            "relative to standard Transformer attention (1706.03762)."
        ),
        expected_answer=(
            "FlashAttention computes exact attention with IO-aware tiling, reducing HBM reads "
            "and writes and memory footprint from quadratic to linear in sequence length."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESULT_COMPARISON,
        preferred_split="dev",
        arxiv_ids=("2305.18290", "2203.02155"),
        keywords=("win rate", "reward", "ppo"),
        question=(
            "Compare the alignment quality results of DPO (2305.18290) against PPO-based RLHF "
            "baselines such as InstructGPT (2203.02155)."
        ),
        expected_answer=(
            "DPO matches or exceeds PPO-based RLHF preference alignment metrics while "
            "avoiding explicit reward modeling and online reinforcement learning instability."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESULT_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2309.06180", "2205.14135"),
        keywords=("throughput", "memory", "kv"),
        question=(
            "Compare what inference bottlenecks vLLM PagedAttention (2309.06180) and "
            "FlashAttention (2205.14135) improve."
        ),
        expected_answer=(
            "vLLM eliminates KV-cache fragmentation via virtual memory paging to raise "
            "serving throughput, whereas FlashAttention optimizes attention kernel IO."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESULT_COMPARISON,
        preferred_split="test",
        arxiv_ids=("2310.11511", "2005.11401"),
        keywords=("factuality", "citation", "retrieval"),
        question=(
            "Compare how Self-RAG (2310.11511) evaluates grounding and generation quality "
            "relative to standard RAG (2005.11401)."
        ),
        expected_answer=(
            "Self-RAG uses adaptive retrieval and reflection tokens to critique passage "
            "support and citation accuracy, whereas standard RAG always retrieves a fixed "
            "top-k set."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_PAPER_REASONING,
        preferred_split="dev",
        arxiv_ids=("2005.11401", "2212.10496"),
        keywords=("retrieval", "document", "query"),
        question=(
            "Why might combining HyDE hypothetical document embeddings (2212.10496) with RAG "
            "(2005.11401) improve zero-shot dense retrieval?"
        ),
        expected_answer=(
            "HyDE transforms a short query into a hypothetical document before embedding, "
            "bridging the query-document distribution gap for RAG's dense retrieval index."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_PAPER_REASONING,
        preferred_split="dev",
        arxiv_ids=("2106.09685", "2305.14314"),
        keywords=("lora", "memory", "quantized"),
        question=(
            "Explain how QLoRA (2305.14314) builds directly on LoRA (2106.09685) to reduce "
            "GPU memory during fine-tuning."
        ),
        expected_answer=(
            "QLoRA retains LoRA's frozen base weights and trainable low-rank adapters while "
            "compressing the frozen base model to 4-bit NF4 precision."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_PAPER_REASONING,
        preferred_split="test",
        arxiv_ids=("2201.11903", "2210.03629"),
        keywords=("reasoning", "action", "prompt"),
        question=(
            "How do Chain-of-Thought prompting (2201.11903) and ReAct (2210.03629) complement "
            "each other for multi-step reasoning tasks?"
        ),
        expected_answer=(
            "Chain-of-Thought provides internal step-by-step reasoning traces, while ReAct "
            "interleaves reasoning with external actions and observations to reduce "
            "hallucination."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_PAPER_REASONING,
        preferred_split="test",
        arxiv_ids=("2312.10997", "2310.11511"),
        keywords=("retrieval", "reflection", "hallucination"),
        question=(
            "Synthesize how Self-RAG (2310.11511) addresses the retrieval-generation "
            "taxonomy challenges identified in the RAG survey (2312.10997)."
        ),
        expected_answer=(
            "Self-RAG exemplifies modular and adaptive RAG strategies highlighted in the "
            "survey by deciding when to retrieve and self-critiquing generated claims."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_HOP,
        preferred_split="dev",
        arxiv_ids=("1706.03762", "2205.14135"),
        keywords=("attention", "hbm", "io"),
        question=(
            "Which quadratic bottleneck introduced by scaled dot-product attention in "
            "1706.03762 does FlashAttention (2205.14135) optimize via IO-aware tiling?"
        ),
        expected_answer=(
            "FlashAttention targets the quadratic attention score matrix materialization and "
            "HBM memory IO overhead of scaled dot-product attention."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_HOP,
        preferred_split="dev",
        arxiv_ids=("2004.04906", "2005.11401"),
        keywords=("dpr", "faiss", "index"),
        question=(
            "Which dense retriever architecture from 2004.04906 serves as the non-parametric "
            "retrieval index in RAG (2005.11401)?"
        ),
        expected_answer=(
            "RAG uses the Dense Passage Retriever (DPR) dual-encoder from 2004.04906 paired "
            "with a FAISS index over Wikipedia passages."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_HOP,
        preferred_split="test",
        arxiv_ids=("2203.02155", "2305.18290"),
        keywords=("bradley-terry", "kl", "reward"),
        question=(
            "How does the KL-constrained reward objective used in RLHF (2203.02155) map "
            "algebraically to the binary cross-entropy loss in DPO (2305.18290)?"
        ),
        expected_answer=(
            "Solving the KL-regularized RLHF objective yields a closed-form relation between "
            "reward and policy ratios, which DPO plugs into the Bradley-Terry preference "
            "model."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.MULTI_HOP,
        preferred_split="test",
        arxiv_ids=("2302.13971", "2305.14314"),
        keywords=("llama", "qlora", "fine-tuning"),
        question=(
            "Which open-weight base model family introduced in 2302.13971 is fine-tuned with "
            "4-bit NormalFloat quantization in QLoRA (2305.14314)?"
        ),
        expected_answer=(
            "QLoRA demonstrates 4-bit NormalFloat fine-tuning across open-weight base models "
            "including the LLaMA model family introduced in 2302.13971."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.TABLE_EQUATION,
        preferred_split="dev",
        arxiv_ids=("1706.03762",),
        keywords=("sqrt", "softmax", "attention"),
        question=(
            "Write the scaled dot-product attention equation from 'Attention Is All You "
            "Need' (1706.03762) and explain the scaling factor."
        ),
        expected_answer=(
            "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V; dividing by sqrt(d_k) "
            "prevents large dot products from pushing softmax into small-gradient regions."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.TABLE_EQUATION,
        preferred_split="dev",
        arxiv_ids=("2006.11239",),
        keywords=("noise", "epsilon", "objective"),
        question=(
            "What simplified variational training objective equation is used to predict "
            "noise in DDPM (2006.11239)?"
        ),
        expected_answer=(
            "DDPM optimizes a simplified mean-squared error loss between added Gaussian "
            "noise epsilon and the denoising network prediction across sampled timesteps."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.TABLE_EQUATION,
        preferred_split="test",
        arxiv_ids=("2203.15556",),
        keywords=("compute", "parameter", "scaling"),
        question=(
            "What compute-optimal scaling relationship between model parameters and training "
            "tokens is derived in Chinchilla (2203.15556)?"
        ),
        expected_answer=(
            "Chinchilla finds that model size and the number of training tokens should scale "
            "equally with compute budget rather than scaling parameters disproportionately."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.TABLE_EQUATION,
        preferred_split="test",
        arxiv_ids=("2402.03300",),
        keywords=("grpo", "advantage", "group"),
        question=(
            "How does Group Relative Policy Optimization in DeepSeekMath (2402.03300) "
            "compute advantage values without a separate critic model?"
        ),
        expected_answer=(
            "GRPO samples a group of outputs per prompt and normalizes each output reward "
            "relative to the group mean and standard deviation as the advantage baseline."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESEARCH_LIMITATION,
        preferred_split="dev",
        arxiv_ids=("2005.14165",),
        keywords=("limitation", "bias", "sample"),
        question=(
            "What key limitations or risks regarding generalization, bias, and sample "
            "efficiency are discussed in GPT-3 (2005.14165)?"
        ),
        expected_answer=(
            "GPT-3 notes weaknesses in text synthesis coherence and certain reasoning tasks, "
            "poor sample efficiency relative to humans, and societal biases inherited from "
            "web data."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESEARCH_LIMITATION,
        preferred_split="dev",
        arxiv_ids=("2103.00020",),
        keywords=("limitation", "zero-shot", "failure"),
        question=(
            "What zero-shot classification and out-of-distribution limitations are noted for "
            "CLIP (2103.00020)?"
        ),
        expected_answer=(
            "CLIP documents weaker performance on fine-grained or abstract tasks such as "
            "counting and out-of-distribution datasets far from web image-text pairs."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESEARCH_LIMITATION,
        preferred_split="test",
        arxiv_ids=("2307.09288",),
        keywords=("limitation", "safety", "hallucination"),
        question=(
            "What safety, bias, and knowledge-cutoff limitations are reported in Llama 2 "
            "(2307.09288)?"
        ),
        expected_answer=(
            "Llama 2 reports residual risks of inaccurate or biased generations, sensitivity "
            "to adversarial prompts, and frozen knowledge limited by training data cutoff."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.RESEARCH_LIMITATION,
        preferred_split="test",
        arxiv_ids=("2210.03629",),
        keywords=("limitation", "loop", "error"),
        question=(
            "What failure modes and limitations of interleaved reasoning-acting trajectories "
            "are described in ReAct (2210.03629)?"
        ),
        expected_answer=(
            "ReAct observes repetitive action loops, uninformative retrieval responses, and "
            "error propagation along long reasoning-action trajectories."
        ),
    ),
    CuratedSpec(
        category=EvalCategory.UNANSWERABLE,
        preferred_split="dev",
        question=(
            "What dosage of metformin is prescribed in stage-3 clinical trials reported in "
            "this corpus?"
        ),
        expected_answer=_UNANSWERABLE_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.UNANSWERABLE,
        preferred_split="dev",
        question=(
            "Which titanium alloy thermal tolerance threshold is specified for supersonic "
            "jet turbine blades in the indexed papers?"
        ),
        expected_answer=_UNANSWERABLE_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.UNANSWERABLE,
        preferred_split="test",
        question=(
            "What was the exact municipal transit budget of Kyoto in fiscal year 2024 "
            "according to the corpus?"
        ),
        expected_answer=_UNANSWERABLE_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.UNANSWERABLE,
        preferred_split="test",
        question=(
            "What internal benchmark score did an unreleased 2029 proprietary quantum "
            "processor achieve in the indexed papers?"
        ),
        expected_answer=_UNANSWERABLE_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.AMBIGUOUS,
        preferred_split="dev",
        question="Which model performs better?",
        expected_answer=_AMBIGUOUS_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.AMBIGUOUS,
        preferred_split="dev",
        question="Explain how the attention mechanism works.",
        expected_answer=_AMBIGUOUS_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.AMBIGUOUS,
        preferred_split="test",
        question="What learning rate should be used for fine-tuning?",
        expected_answer=_AMBIGUOUS_EXPECTED,
    ),
    CuratedSpec(
        category=EvalCategory.AMBIGUOUS,
        preferred_split="test",
        question="Compare the two approaches on the standard benchmark.",
        expected_answer=_AMBIGUOUS_EXPECTED,
    ),
)

_UNANSWERABLE_FILL_POOL: tuple[str, ...] = (
    "What salinity gradient was measured in the Mariana Trench expedition cited by this corpus?",
    "Which antifungal compound is recommended for wheat rust control in the indexed papers?",
    "What annual hydroelectric output did Itaipu Dam achieve in 2022 according to these papers?",
    "Which dental resin curing wavelength is mandated by ISO protocols in the corpus?",
    "What seismic magnitude cutoff was applied in the Cascadia subduction model in this corpus?",
    "Which medieval mortar lime-to-sand ratio preserved Roman aqueduct arches in these papers?",
    "What corporate tax depreciation schedule applies to freight locomotives in the corpus?",
    "Which catalyst pressure maximizes ammonia yield in the Haber-Bosch study in these papers?",
    "What orbital inclination is assigned to the Europa Clipper gravity flyby in this corpus?",
    "Which orchard irrigation schedule prevents almond blight according to the indexed papers?",
    "What blood-pressure target is established for pediatric hypertension trials in the corpus?",
    "Which glacier calving velocity was recorded on Greenland in 2023 inside these papers?",
    "What maritime container tariff applies to Rotterdam port berths in the indexed corpus?",
    "Which ceramic kiln firing curve prevents porcelain warping in the referenced studies?",
    "What avian migration altitude was logged by radar across the Alps in this corpus?",
    "Which asphalt binder grade reduces freeze-thaw rutting in Maine highways in these papers?",
    "What vitamin D serum threshold defines deficiency in the cardiology cohort of this corpus?",
    "Which lithium brine evaporation rate is reported for Atacama salars in these papers?",
    "What patent filing fee applies to provisional utility applications in this corpus?",
    "Which timber kiln moisture target prevents oak flooring cupping in the indexed papers?",
    "What stratospheric ozone column value occurred over Antarctica in 2021 in these papers?",
    "Which hydraulic fluid viscosity index is required for cargo aircraft flaps in this corpus?",
    "What archaeological radiocarbon date was measured for Pompeii bread ovens in these papers?",
    "Which fermentation temperature profile yields lager ester suppression in this corpus?",
)

_AMBIGUOUS_FILL_POOL: tuple[str, ...] = (
    "How much memory does it require?",
    "Does this method actually improve accuracy?",
    "What are the main trade-offs here?",
    "Why is the newer version faster than the older one?",
    "Which dataset should we evaluate on first?",
    "Is fine-tuning worth the compute cost?",
    "How many layers are used in the architecture?",
    "What caused the performance drop in the experiments?",
    "Can this approach scale to longer inputs?",
    "Which retrieval strategy works best in practice?",
    "How do the authors measure hallucination rate?",
    "What baseline was beaten by the proposed method?",
    "Why did they freeze those parameters?",
    "How big is the training corpus?",
    "Does quantization hurt downstream quality?",
    "What optimization trick made training stable?",
    "Is the latency acceptable for production?",
    "Which paper introduced that benchmark result?",
    "How should we tune the temperature and top-k settings?",
    "What limitation matters most for deployment?",
    "Are the two training objectives equivalent?",
    "Which encoder variant gives better recall?",
    "How does it handle out-of-distribution inputs?",
)


def _collapse_excerpt(text: str, max_chars: int = 280) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    truncated = collapsed[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{truncated}..." if truncated else f"{collapsed[:max_chars]}..."


def _keyword_score(chunk: IndexedChunkRecord, keywords: tuple[str, ...]) -> int:
    haystack = f"{chunk.section_title} {chunk.text}".lower()
    return sum(1 for kw in keywords if kw.lower() in haystack)


def _best_chunk_for_keywords(
    paper: IndexedPaperRecord,
    keywords: tuple[str, ...],
    *,
    require_match: bool,
) -> IndexedChunkRecord | None:
    if not paper.chunks:
        return None
    best_chunk = paper.chunks[0]
    best_score = _keyword_score(best_chunk, keywords)
    for chunk in paper.chunks[1:]:
        score = _keyword_score(chunk, keywords)
        if score > best_score:
            best_score = score
            best_chunk = chunk
    if require_match and best_score == 0:
        return None
    return best_chunk


def _rank_chunks(
    paper: IndexedPaperRecord,
    keywords: tuple[str, ...],
) -> list[IndexedChunkRecord]:
    return sorted(
        paper.chunks,
        key=lambda chunk: (-_keyword_score(chunk, keywords), chunk.chunk_index),
    )


def _short_title(paper: IndexedPaperRecord) -> str:
    title = " ".join(paper.title.split())
    return title if len(title) <= 68 else f"{title[:65].rstrip()}..."


def _section_anchor(chunk: IndexedChunkRecord) -> str:
    section = " ".join(chunk.section_title.split()) or "Body"
    return f"section '{section}' (page {chunk.page_number}, {chunk.passage_id})"


def _single_question_text(
    category: EvalCategory,
    paper: IndexedPaperRecord,
    chunk: IndexedChunkRecord,
    variant: int,
) -> str:
    title = _short_title(paper)
    anchor = _section_anchor(chunk)
    templates: dict[EvalCategory, tuple[str, ...]] = {
        EvalCategory.SINGLE_PAPER_FACTUAL: (
            f"In '{title}' ({paper.arxiv_id}), what key claim is stated in {anchor}?",
            f"According to {anchor} of {paper.arxiv_id} ('{title}'), what factual detail "
            "is reported?",
            f"Summarize the primary technical fact presented in {anchor} of '{title}' "
            f"({paper.arxiv_id}).",
        ),
        EvalCategory.METHODOLOGY_EXTRACTION: (
            f"What methodological step is described in {anchor} of '{title}' ({paper.arxiv_id})?",
            f"From {anchor} of {paper.arxiv_id} ('{title}'), how is the proposed technique "
            "implemented or trained?",
            f"Extract the core procedure or design choice detailed in {anchor} of '{title}' "
            f"({paper.arxiv_id}).",
        ),
        EvalCategory.TABLE_EQUATION: (
            f"What quantitative finding, table detail, or formulation appears in {anchor} "
            f"of '{title}' ({paper.arxiv_id})?",
            f"Identify the numerical metric or equation element discussed in {anchor} of "
            f"{paper.arxiv_id} ('{title}').",
            f"What mathematical or tabular evidence is presented in {anchor} of '{title}' "
            f"({paper.arxiv_id})?",
        ),
        EvalCategory.RESEARCH_LIMITATION: (
            f"What limitation, constraint, or open challenge is indicated in {anchor} of "
            f"'{title}' ({paper.arxiv_id})?",
            f"Based on {anchor} of {paper.arxiv_id} ('{title}'), what caveat or failure mode "
            "should readers note?",
            f"What potential weakness or scope boundary is noted in {anchor} of '{title}' "
            f"({paper.arxiv_id})?",
        ),
    }
    options = templates[category]
    base = options[variant % len(options)]
    if variant >= len(options):
        return f"[Focus {variant + 1}] {base}"
    return base


def _multi_question_text(
    category: EvalCategory,
    paper_a: IndexedPaperRecord,
    chunk_a: IndexedChunkRecord,
    paper_b: IndexedPaperRecord,
    chunk_b: IndexedChunkRecord,
    variant: int,
) -> str:
    anchor_a = f"{paper_a.arxiv_id} {chunk_a.passage_id} (p.{chunk_a.page_number})"
    anchor_b = f"{paper_b.arxiv_id} {chunk_b.passage_id} (p.{chunk_b.page_number})"
    title_a = _short_title(paper_a)
    title_b = _short_title(paper_b)
    templates: dict[EvalCategory, tuple[str, ...]] = {
        EvalCategory.ARCHITECTURE_COMPARISON: (
            f"Compare the architectural details in {anchor_a} ('{title_a}') and {anchor_b} "
            f"('{title_b}').",
            f"How do the structural design choices in {anchor_a} differ from {anchor_b}?",
            f"Contrast the model components discussed across '{title_a}' ({anchor_a}) and "
            f"'{title_b}' ({anchor_b}).",
        ),
        EvalCategory.DATASET_COMPARISON: (
            f"Compare the datasets or evaluation setup described in {anchor_a} ('{title_a}') "
            f"and {anchor_b} ('{title_b}').",
            f"What corpus or benchmark differences appear between {anchor_a} and {anchor_b}?",
            f"Contrast the data sources or task benchmarks referenced in '{title_a}' "
            f"({anchor_a}) versus '{title_b}' ({anchor_b}).",
        ),
        EvalCategory.RESULT_COMPARISON: (
            f"Compare the empirical outcomes reported in {anchor_a} ('{title_a}') and "
            f"{anchor_b} ('{title_b}').",
            f"How do the reported results or efficiency trade-offs in {anchor_a} compare "
            f"with {anchor_b}?",
            f"Contrast the evaluation findings documented in '{title_a}' ({anchor_a}) and "
            f"'{title_b}' ({anchor_b}).",
        ),
        EvalCategory.MULTI_PAPER_REASONING: (
            f"Synthesize the joint technical implications of {anchor_a} ('{title_a}') and "
            f"{anchor_b} ('{title_b}').",
            f"How might insights from {anchor_a} and {anchor_b} be combined to improve a "
            "modern NLP pipeline?",
            f"What complementary lesson connects '{title_a}' ({anchor_a}) with '{title_b}' "
            f"({anchor_b})?",
        ),
        EvalCategory.MULTI_HOP: (
            f"Connecting evidence from {anchor_a} ('{title_a}') to {anchor_b} ('{title_b}'), "
            "how does the second passage relate to the first?",
            f"Trace the technical link starting at {anchor_a} and continuing to {anchor_b}.",
            f"Using both '{title_a}' ({anchor_a}) and '{title_b}' ({anchor_b}), answer how "
            "these two concepts depend on each other.",
        ),
    }
    options = templates[category]
    base = options[variant % len(options)]
    if variant >= len(options):
        return f"[Comparison {variant + 1}] {base}"
    return base


def _pick_split(
    preferred: Literal["dev", "test"],
    remaining_dev: int,
    remaining_test: int,
) -> Literal["dev", "test"] | None:
    if preferred == "dev":
        if remaining_dev > 0:
            return "dev"
        if remaining_test > 0:
            return "test"
        return None
    if remaining_test > 0:
        return "test"
    if remaining_dev > 0:
        return "dev"
    return None


def _make_sample_id(
    version: str,
    split: Literal["dev", "test"],
    category: EvalCategory,
    index: int,
) -> str:
    return f"{version}-{split}-{_CATEGORY_SLUGS[category]}-{index:03d}"


def build_dataset_from_records(
    records: list[IndexedPaperRecord],
    version: str = "v1",
) -> tuple[list[EvalSample], list[EvalSample], dict[str, Any]]:
    sorted_papers = sorted(
        (
            IndexedPaperRecord(
                arxiv_id=record.arxiv_id,
                title=record.title,
                abstract=record.abstract,
                chunks=tuple(sorted(record.chunks, key=lambda chunk: chunk.chunk_index)),
            )
            for record in records
            if record.chunks
        ),
        key=lambda item: item.arxiv_id,
    )
    if len(sorted_papers) < 2:
        raise ValueError(
            "At least 2 indexed papers with chunks are required to build multi-paper eval samples"
        )

    papers_by_id = {paper.arxiv_id: paper for paper in sorted_papers}
    dev_by_category: dict[EvalCategory, list[EvalSample]] = {
        category: [] for category in EvalCategory
    }
    test_by_category: dict[EvalCategory, list[EvalSample]] = {
        category: [] for category in EvalCategory
    }
    used_questions: set[str] = set()

    def _add_sample(
        category: EvalCategory,
        split: Literal["dev", "test"],
        question: str,
        expected_answer: str,
        relevant_paper_ids: list[str],
        relevant_passage_ids: list[str],
        relevant_pages: list[int],
        label_status: LabelStatus,
    ) -> None:
        bucket = dev_by_category[category] if split == "dev" else test_by_category[category]
        sample_id = _make_sample_id(version, split, category, len(bucket) + 1)
        sample = EvalSample(
            sample_id=sample_id,
            question=question,
            expected_answer=expected_answer,
            relevant_paper_ids=relevant_paper_ids,
            relevant_passage_ids=relevant_passage_ids,
            relevant_pages=relevant_pages,
            category=category,
            split=split,
            label_status=label_status,
            dataset_version=version,
        )
        bucket.append(sample)
        used_questions.add(normalize_question(question))

    for spec in CURATED_SPECS:
        dev_target, test_target = CATEGORY_TARGETS[spec.category]
        split = _pick_split(
            spec.preferred_split,
            dev_target - len(dev_by_category[spec.category]),
            test_target - len(test_by_category[spec.category]),
        )
        if split is None:
            continue
        norm_q = normalize_question(spec.question)
        if norm_q in used_questions:
            continue

        if spec.category in {EvalCategory.UNANSWERABLE, EvalCategory.AMBIGUOUS}:
            _add_sample(
                category=spec.category,
                split=split,
                question=spec.question,
                expected_answer=spec.expected_answer,
                relevant_paper_ids=[],
                relevant_passage_ids=[],
                relevant_pages=[],
                label_status=LabelStatus.CURATED_VERIFIED,
            )
            continue

        if not all(arxiv_id in papers_by_id for arxiv_id in spec.arxiv_ids):
            continue
        matched_chunks: list[IndexedChunkRecord] = []
        matched_papers: list[str] = []
        for arxiv_id in spec.arxiv_ids:
            chunk = _best_chunk_for_keywords(
                papers_by_id[arxiv_id],
                spec.keywords,
                require_match=True,
            )
            if chunk is None:
                matched_chunks = []
                break
            matched_chunks.append(chunk)
            matched_papers.append(arxiv_id)
        if not matched_chunks:
            continue

        _add_sample(
            category=spec.category,
            split=split,
            question=spec.question,
            expected_answer=spec.expected_answer,
            relevant_paper_ids=list(dict.fromkeys(matched_papers)),
            relevant_passage_ids=list(dict.fromkeys(chunk.passage_id for chunk in matched_chunks)),
            relevant_pages=sorted({chunk.page_number for chunk in matched_chunks}),
            label_status=LabelStatus.CURATED_VERIFIED,
        )

    pairs: list[tuple[IndexedPaperRecord, IndexedPaperRecord]] = [
        (sorted_papers[i], sorted_papers[j])
        for i in range(len(sorted_papers))
        for j in range(i + 1, len(sorted_papers))
    ]

    for category in EvalCategory:
        dev_target, test_target = CATEGORY_TARGETS[category]
        needed_splits: list[Literal["dev", "test"]] = []
        needed_splits.extend(["dev"] * (dev_target - len(dev_by_category[category])))
        needed_splits.extend(["test"] * (test_target - len(test_by_category[category])))
        if not needed_splits:
            continue

        if category == EvalCategory.UNANSWERABLE:
            pool_idx = 0
            for split in needed_splits:
                while pool_idx < len(_UNANSWERABLE_FILL_POOL):
                    candidate_q = _UNANSWERABLE_FILL_POOL[pool_idx]
                    pool_idx += 1
                    if normalize_question(candidate_q) not in used_questions:
                        break
                else:
                    raise ValueError("Exhausted unanswerable question fill pool")
                _add_sample(
                    category=category,
                    split=split,
                    question=candidate_q,
                    expected_answer=_UNANSWERABLE_EXPECTED,
                    relevant_paper_ids=[],
                    relevant_passage_ids=[],
                    relevant_pages=[],
                    label_status=LabelStatus.UNVERIFIED_GENERATED,
                )
            continue

        if category == EvalCategory.AMBIGUOUS:
            pool_idx = 0
            for split in needed_splits:
                while pool_idx < len(_AMBIGUOUS_FILL_POOL):
                    candidate_q = _AMBIGUOUS_FILL_POOL[pool_idx]
                    pool_idx += 1
                    if normalize_question(candidate_q) not in used_questions:
                        break
                else:
                    raise ValueError("Exhausted ambiguous question fill pool")
                _add_sample(
                    category=category,
                    split=split,
                    question=candidate_q,
                    expected_answer=_AMBIGUOUS_EXPECTED,
                    relevant_paper_ids=[],
                    relevant_passage_ids=[],
                    relevant_pages=[],
                    label_status=LabelStatus.UNVERIFIED_GENERATED,
                )
            continue

        keywords = _CATEGORY_KEYWORDS[category]
        if category in _SINGLE_CATEGORIES:
            ranked_by_paper = {
                paper.arxiv_id: _rank_chunks(paper, keywords) for paper in sorted_papers
            }
            attempt = 0
            for split in needed_splits:
                while True:
                    paper = sorted_papers[attempt % len(sorted_papers)]
                    ranked = ranked_by_paper[paper.arxiv_id]
                    round_idx = attempt // len(sorted_papers)
                    chunk = ranked[round_idx % len(ranked)]
                    variant = round_idx // len(ranked)
                    question = _single_question_text(category, paper, chunk, variant)
                    attempt += 1
                    if normalize_question(question) not in used_questions:
                        break
                expected_answer = (
                    f"From {paper.arxiv_id} ({chunk.passage_id}): "
                    f"{_collapse_excerpt(chunk.text, 280)}"
                )
                _add_sample(
                    category=category,
                    split=split,
                    question=question,
                    expected_answer=expected_answer,
                    relevant_paper_ids=[paper.arxiv_id],
                    relevant_passage_ids=[chunk.passage_id],
                    relevant_pages=[chunk.page_number],
                    label_status=LabelStatus.UNVERIFIED_GENERATED,
                )
            continue

        if category in _MULTI_CATEGORIES:
            ranked_by_paper = {
                paper.arxiv_id: _rank_chunks(paper, keywords) for paper in sorted_papers
            }
            attempt = 0
            for split in needed_splits:
                while True:
                    paper_a, paper_b = pairs[attempt % len(pairs)]
                    ranked_a = ranked_by_paper[paper_a.arxiv_id]
                    ranked_b = ranked_by_paper[paper_b.arxiv_id]
                    round_idx = attempt // len(pairs)
                    chunk_a = ranked_a[round_idx % len(ranked_a)]
                    chunk_b = ranked_b[round_idx % len(ranked_b)]
                    variant = round_idx // max(len(ranked_a), len(ranked_b))
                    question = _multi_question_text(
                        category, paper_a, chunk_a, paper_b, chunk_b, variant
                    )
                    attempt += 1
                    if normalize_question(question) not in used_questions:
                        break
                expected_answer = (
                    f"[{paper_a.arxiv_id}] {_collapse_excerpt(chunk_a.text, 150)} | "
                    f"[{paper_b.arxiv_id}] {_collapse_excerpt(chunk_b.text, 150)}"
                )
                _add_sample(
                    category=category,
                    split=split,
                    question=question,
                    expected_answer=expected_answer,
                    relevant_paper_ids=[paper_a.arxiv_id, paper_b.arxiv_id],
                    relevant_passage_ids=[chunk_a.passage_id, chunk_b.passage_id],
                    relevant_pages=sorted({chunk_a.page_number, chunk_b.page_number}),
                    label_status=LabelStatus.UNVERIFIED_GENERATED,
                )

    dev_samples = [sample for category in EvalCategory for sample in dev_by_category[category]]
    test_samples = [sample for category in EvalCategory for sample in test_by_category[category]]
    metadata = {
        "generated_at": datetime.now(UTC).isoformat(),
        "paper_count": len(sorted_papers),
        "paper_ids": [paper.arxiv_id for paper in sorted_papers],
        "chunk_count": sum(len(paper.chunks) for paper in sorted_papers),
        "source": "build_eval_dataset.py",
    }
    return dev_samples, test_samples, metadata


async def load_indexed_papers(session: AsyncSession) -> list[IndexedPaperRecord]:
    paper_rows = (
        await session.execute(
            select(Paper)
            .where(Paper.ingestion_status == "indexed")
            .order_by(Paper.arxiv_id.asc())
        )
    ).scalars().all()
    if not paper_rows:
        return []

    paper_ids = [paper.id for paper in paper_rows]
    chunk_rows = (
        await session.execute(
            select(Chunk)
            .where(Chunk.paper_id.in_(paper_ids))
            .order_by(Chunk.paper_id.asc(), Chunk.chunk_index.asc())
        )
    ).scalars().all()

    chunks_by_paper: dict[Any, list[IndexedChunkRecord]] = {paper.id: [] for paper in paper_rows}
    for chunk in chunk_rows:
        chunks_by_paper[chunk.paper_id].append(
            IndexedChunkRecord(
                passage_id=chunk.passage_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                text=chunk.text,
            )
        )

    return [
        IndexedPaperRecord(
            arxiv_id=paper.arxiv_id,
            title=paper.title,
            abstract=paper.abstract,
            chunks=tuple(chunks_by_paper[paper.id]),
        )
        for paper in paper_rows
        if chunks_by_paper[paper.id]
    ]


async def build_and_save_dataset(
    session: AsyncSession,
    version: str = "v1",
    output_dir: Path | str = Path("data/eval"),
) -> Path:
    records = await load_indexed_papers(session)
    dev_samples, test_samples, metadata = build_dataset_from_records(records, version=version)
    loader = EvalDatasetLoader(output_dir)
    return loader.save_dataset(version, dev_samples, test_samples, metadata=metadata)


def promote_dataset_samples(
    version: str,
    sample_ids: list[str],
    output_dir: Path | str = Path("data/eval"),
    new_status: LabelStatus = LabelStatus.HUMAN_VERIFIED,
) -> int:
    loader = EvalDatasetLoader(output_dir)
    return loader.promote_samples(version, sample_ids, new_status=new_status)


def _expand_csv_args(values: list[str]) -> list[str]:
    expanded: list[str] = []
    for raw in values:
        for item in raw.split(","):
            stripped = item.strip()
            if stripped:
                expanded.append(stripped)
    return expanded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build or promote versioned Solomon retrieval evaluation datasets"
    )
    parser.add_argument("--version", default="v1", help="Dataset version identifier")
    parser.add_argument(
        "--output-dir",
        default="data/eval",
        help="Root directory holding versioned evaluation datasets",
    )
    parser.add_argument(
        "--promote-ids",
        nargs="*",
        default=None,
        help="Sample IDs (space- or comma-separated) to promote without rebuilding",
    )
    parser.add_argument(
        "--new-status",
        choices=[status.value for status in LabelStatus],
        default=LabelStatus.HUMAN_VERIFIED.value,
        help="Target label_status when using --promote-ids",
    )
    return parser


async def _build_async(version: str, output_dir: Path) -> dict[str, Any]:
    settings = get_settings()
    db_manager = DatabaseManager(settings.database_url)
    try:
        async with db_manager.async_session() as session:
            version_dir = await build_and_save_dataset(
                session=session,
                version=version,
                output_dir=output_dir,
            )
    finally:
        await db_manager.close()
    manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    return {
        "dataset_dir": str(version_dir),
        "total_samples": manifest["total_samples"],
        "split_counts": manifest["split_counts"],
        "label_status_counts": manifest["label_status_counts"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)

    if args.promote_ids is not None:
        sample_ids = _expand_csv_args(args.promote_ids)
        promoted = promote_dataset_samples(
            version=args.version,
            sample_ids=sample_ids,
            output_dir=output_dir,
            new_status=LabelStatus(args.new_status),
        )
        print(
            json.dumps(
                {
                    "version": args.version,
                    "promoted_count": promoted,
                    "new_status": args.new_status,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    summary = asyncio.run(_build_async(args.version, output_dir))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
