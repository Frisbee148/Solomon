import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, streamQuery } from "../api/client";
import { ComparisonSection } from "../components/ComparisonSection";
import { CostSection } from "../components/CostSection";
import { GenerationSection } from "../components/GenerationSection";
import { OverviewSection } from "../components/OverviewSection";
import { ResearchChat } from "../components/ResearchChat";
import { RetrievalSection, buildRetrievalChartModel } from "../components/RetrievalSection";
import { SystemSection } from "../components/SystemSection";
import type {
  DashboardSummary,
  ExperimentComparison,
  ExperimentResponse,
  QueryResponse,
  TelemetrySummary
} from "../types/api";

const EXP_A: ExperimentResponse = {
  id: "11111111-1111-1111-1111-111111111111",
  name: "BM25 Baseline",
  config_id: "bm25_top10",
  dataset_version: "v1",
  dataset_split: "test",
  config_json: {
    retrieval_mode: "bm25",
    top_k: 10,
    llm_model: "Qwen/Qwen2.5-7B-Instruct",
    embedding_model: "BAAI/bge-small-en-v1.5"
  },
  retrieval_metrics: {
    "recall@5": 0.45,
    "recall@10": 0.62,
    "recall@20": null,
    "recall@50": 0.81,
    "mrr@10": 0.52,
    "ndcg@10": 0.55
  },
  generation_metrics: {
    faithfulness: null,
    answer_relevancy: null,
    answer_correctness: null,
    context_precision: null,
    context_recall: null,
    citation_precision: 0.75,
    citation_coverage: 0.8,
    citation_recall: 0.6,
    unsupported_claim_rate: 0.0,
    abstention_accuracy: 0.9,
    multi_hop_accuracy: null,
    ragas_error: "HF quota exceeded [REDACTED]"
  },
  latency_metrics: {
    end_to_end_ms: { p50: 45, p95: 80, p99: 110, count: 10 },
    ttft_ms: { p50: null, p95: null, p99: null, count: 0 },
    stages_ms: { bm25: { p50: 12, p95: 20, p99: 25, count: 10 } }
  },
  cost_metrics: {
    total_input_tokens: 1000,
    total_output_tokens: 250,
    total_tokens: 1250,
    total_cost_usd: 0,
    avg_cost_per_query_usd: 0,
    estimated_cost_per_1k_queries_usd: 0,
    priced_sample_count: 10,
    unpriced_sample_count: 0,
    sample_count: 10
  },
  status: "completed",
  created_at: "2026-12-28T10:00:00Z",
  completed_at: "2026-12-28T10:05:00Z",
  sample_count: 10
};

const EXP_B: ExperimentResponse = {
  ...EXP_A,
  id: "22222222-2222-2222-2222-222222222222",
  name: "Hybrid Rerank Run",
  config_id: "hybrid_rerank_top10",
  config_json: {
    retrieval_mode: "hybrid_rerank",
    top_k: 10,
    llm_model: "Qwen/Qwen2.5-7B-Instruct",
    embedding_model: "BAAI/bge-small-en-v1.5"
  },
  retrieval_metrics: {
    "recall@5": 0.61,
    "recall@10": 0.78,
    "recall@20": 0.85,
    "recall@50": 0.91,
    "mrr@10": 0.7,
    "ndcg@10": 0.73
  },
  cost_metrics: {
    total_input_tokens: 2400,
    total_output_tokens: 600,
    total_tokens: 3000,
    total_cost_usd: 0.012,
    avg_cost_per_query_usd: 0.0012,
    estimated_cost_per_1k_queries_usd: 1.2,
    priced_sample_count: 10,
    unpriced_sample_count: 0,
    sample_count: 10
  }
};

const COMPARISON_RESPONSE: ExperimentComparison = {
  experiment_a: {
    id: EXP_A.id,
    name: EXP_A.name,
    config_id: EXP_A.config_id,
    dataset_version: EXP_A.dataset_version,
    dataset_split: EXP_A.dataset_split,
    status: EXP_A.status,
    config_json: EXP_A.config_json,
    created_at: EXP_A.created_at,
    completed_at: EXP_A.completed_at
  },
  experiment_b: {
    id: EXP_B.id,
    name: EXP_B.name,
    config_id: EXP_B.config_id,
    dataset_version: EXP_B.dataset_version,
    dataset_split: EXP_B.dataset_split,
    status: EXP_B.status,
    config_json: EXP_B.config_json,
    created_at: EXP_B.created_at,
    completed_at: EXP_B.completed_at
  },
  retrieval: {
    "recall@10": {
      value_a: 0.62,
      value_b: 0.78,
      absolute_delta: 0.16,
      relative_delta: 0.2580645
    }
  },
  generation: {
    faithfulness: {
      value_a: null,
      value_b: 0.85,
      absolute_delta: null,
      relative_delta: null
    }
  },
  latency: {
    "end_to_end_ms.p95": {
      value_a: 80,
      value_b: 140,
      absolute_delta: 60,
      relative_delta: 0.75
    }
  },
  cost: {
    avg_cost_per_query_usd: {
      value_a: 0,
      value_b: 0.0012,
      absolute_delta: 0.0012,
      relative_delta: null
    }
  }
};

const TELEMETRY_SUMMARY: TelemetrySummary = {
  window_hours: 24,
  cold_start_filter: null,
  total_requests: 25,
  rps: 0.125,
  error_count: 0,
  error_rate: 0,
  timeout_count: 1,
  timeout_rate: 0.04,
  cache_hits: 5,
  cache_hit_rate: 0.2,
  cold_start_count: 3,
  warm_count: 22,
  end_to_end_ms: { p50: 120, p95: 340, p99: 520, count: 25 },
  ttft_ms: { p50: 45, p95: 110, p99: 150, count: 10 },
  cold_start_end_to_end_ms: { p50: 410, p95: 510, p99: 520, count: 3 },
  warm_end_to_end_ms: { p50: 110, p95: 250, p99: 310, count: 22 },
  stage_latencies_ms: {
    query_embedding: { p50: 18, p95: 32, p99: 40, count: 20 },
    bm25: { p50: 5, p95: 9, p99: 12, count: 25 }
  },
  by_mode: {
    hybrid_rerank: {
      request_count: 25,
      cache_hit_rate: 0.2,
      end_to_end_ms: { p50: 120, p95: 340, p99: 520, count: 25 },
      ttft_ms: { p50: 45, p95: 110, p99: 150, count: 10 },
      total_cost_usd: 0,
      estimated_cost_per_1k_queries_usd: 0
    }
  },
  tokens: {
    input_tokens: 3200,
    output_tokens: 640,
    embedding_tokens: 450,
    total_tokens: 4290
  },
  cost: {
    total_cost_usd: 0,
    cost_per_query_usd: 0,
    estimated_cost_per_1k_queries_usd: 0,
    priced_request_count: 25,
    unpriced_request_count: 0
  },
  generated_at: "2026-12-28T10:10:00Z"
};

const DASHBOARD_SUMMARY: DashboardSummary = {
  overview: {
    total_papers: 26,
    indexed_papers: 26,
    failed_papers: 0,
    total_chunks: 1420,
    corpus_version: 3,
    total_experiments: 2,
    completed_experiments: 2,
    partial_experiments: 0,
    total_queries_logged: 25,
    latest_experiment_id: EXP_B.id,
    latest_experiment_name: EXP_B.name,
    latest_experiment_config_id: EXP_B.config_id,
    latest_experiment_status: "completed",
    latest_dataset_version: "v1",
    headline_metrics: {
      "recall@10": 0.78,
      "mrr@10": 0.7,
      "ndcg@10": 0.73,
      faithfulness: null,
      citation_precision: 0.75,
      abstention_accuracy: 0.9,
      multi_hop_accuracy: null
    },
    label_status_counts: {
      curated_verified: 44,
      unverified_generated: 196
    }
  },
  retrieval: {
    modes: [
      {
        experiment_id: EXP_A.id,
        name: EXP_A.name,
        config_id: EXP_A.config_id,
        dataset_version: "v1",
        dataset_split: "test",
        status: "completed",
        retrieval_mode: "bm25",
        metrics: EXP_A.retrieval_metrics ?? {},
        created_at: EXP_A.created_at
      },
      {
        experiment_id: EXP_B.id,
        name: EXP_B.name,
        config_id: EXP_B.config_id,
        dataset_version: "v1",
        dataset_split: "test",
        status: "completed",
        retrieval_mode: "hybrid_rerank",
        metrics: EXP_B.retrieval_metrics ?? {},
        created_at: EXP_B.created_at
      }
    ],
    best_recall_at_10: 0.78,
    best_ndcg_at_10: 0.73,
    best_mrr_at_10: 0.7,
    best_config_id: EXP_B.config_id
  },
  generation: {
    latest_experiment_id: EXP_B.id,
    latest_config_id: EXP_B.config_id,
    faithfulness: null,
    answer_relevancy: null,
    answer_correctness: null,
    context_precision: null,
    context_recall: null,
    citation_precision: 0.75,
    citation_coverage: 0.8,
    citation_recall: 0.6,
    unsupported_claim_rate: 0.0,
    abstention_accuracy: 0.9,
    multi_hop_accuracy: null,
    ragas_error: "HF quota exceeded [REDACTED]",
    label_provenance: {
      curated_verified: {
        count: 44,
        retrieval_metrics: { "recall@10": 0.82 },
        generation_metrics: { citation_precision: 0.85, faithfulness: null }
      }
    },
    by_experiment: [
      {
        experiment_id: EXP_B.id,
        name: EXP_B.name,
        config_id: EXP_B.config_id,
        retrieval_mode: "hybrid_rerank",
        status: "completed",
        faithfulness: null,
        answer_relevancy: null,
        answer_correctness: null,
        context_precision: null,
        context_recall: null,
        citation_precision: 0.75,
        citation_coverage: 0.8,
        citation_recall: 0.6,
        unsupported_claim_rate: 0.0,
        abstention_accuracy: 0.9,
        multi_hop_accuracy: null,
        ragas_error: "HF quota exceeded [REDACTED]"
      }
    ]
  },
  system: {
    telemetry: TELEMETRY_SUMMARY,
    latest_experiment_latency: EXP_B.latency_metrics
  },
  cost: {
    live_cost: TELEMETRY_SUMMARY.cost,
    live_tokens: TELEMETRY_SUMMARY.tokens,
    experiment_total_cost_usd: 0.012,
    experiment_avg_cost_per_query_usd: 0.0012,
    experiment_estimated_cost_per_1k_queries_usd: 1.2,
    experiment_total_input_tokens: 2400,
    experiment_total_output_tokens: 600,
    by_experiment: [
      {
        experiment_id: EXP_A.id,
        name: EXP_A.name,
        config_id: EXP_A.config_id,
        retrieval_mode: "bm25",
        total_cost_usd: 0,
        avg_cost_per_query_usd: 0,
        estimated_cost_per_1k_queries_usd: 0,
        total_input_tokens: 1000,
        total_output_tokens: 250
      },
      {
        experiment_id: EXP_B.id,
        name: EXP_B.name,
        config_id: EXP_B.config_id,
        retrieval_mode: "hybrid_rerank",
        total_cost_usd: 0.012,
        avg_cost_per_query_usd: 0.0012,
        estimated_cost_per_1k_queries_usd: 1.2,
        total_input_tokens: 2400,
        total_output_tokens: 600
      }
    ]
  },
  experiments: [EXP_B, EXP_A],
  generated_at: "2026-12-28T10:12:00Z"
};

function makeSseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    }
  });
  return new Response(stream, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" }
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("Dashboard Sections", () => {
  it("ComparisonSection fetches /api/v1/experiments/compare and renders side-by-side deltas without hardcoding", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(COMPARISON_RESPONSE), {
        status: 200,
        headers: { "Content-Type": "application/json" }
      })
    );

    render(<ComparisonSection experiments={[EXP_B, EXP_A]} />);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        expect.stringContaining("/api/v1/experiments/compare?a="),
        expect.anything()
      );
    });

    expect(await screen.findByText("recall@10")).toBeInTheDocument();
    expect(screen.getByText("0.620")).toBeInTheDocument();
    expect(screen.getByText("0.780")).toBeInTheDocument();
    expect(screen.getByText("+0.160")).toBeInTheDocument();
    expect(screen.getByText("+25.8%")).toBeInTheDocument();

    expect(screen.getByText("faithfulness")).toBeInTheDocument();
    expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("$0.0000")).toBeInTheDocument();
    expect(screen.getByText("$0.0012")).toBeInTheDocument();
    expect(screen.getByText("+$0.0012")).toBeInTheDocument();
    expect(screen.getByText("80.0 ms")).toBeInTheDocument();
    expect(screen.getByText("140.0 ms")).toBeInTheDocument();
    expect(screen.getByText("+60.0 ms")).toBeInTheDocument();
    expect(screen.getByText("+75.0%")).toBeInTheDocument();
  });

  it("ResearchChat streams SSE answer and opens citation detail drawer when clicking [C1]", async () => {
    const user = userEvent.setup();
    const queryResult: QueryResponse = {
      query: "What is scaled dot-product attention?",
      mode: "hybrid_rerank",
      answer: "Scaled dot-product attention divides logits by sqrt(d_k) [C1].",
      citations: [
        {
          marker: "[C1]",
          paper_id: "paper-uuid-1",
          arxiv_id: "1706.03762",
          title: "Attention Is All You Need",
          page_number: 4,
          section_title: "3.2.1 Scaled Dot-Product Attention",
          passage_id: "1706.03762:p4:c0",
          excerpt: "We compute the dot products of the query with all keys and divide each by sqrt(d_k)."
        }
      ],
      abstained: false,
      stage_latencies_ms: {
        query_embedding: 14.2,
        bm25: 6.1,
        vector: 18.4,
        fusion: 1.5,
        rerank: 35.0,
        context_construction: 0.4,
        llm_ttft: 90.0,
        llm_generation: 240.0,
        end_to_end: 315.6
      },
      input_tokens: 420,
      output_tokens: 28,
      model: "Qwen/Qwen2.5-7B-Instruct",
      provider: "huggingface",
      cache_hit: false,
      applied_filters: {},
      rewritten_query: "What is scaled dot-product attention?",
      verification: {
        claims: [
          {
            claim_text: "Scaled dot-product attention divides logits by sqrt(d_k).",
            cited_markers: ["[C1]"],
            supported: true,
            entailment_score: 0.91,
            invalid_markers: []
          }
        ],
        citations: [],
        citation_precision: 1.0,
        citation_coverage: 1.0,
        citation_recall: 1.0,
        unsupported_claim_rate: 0.0,
        abstained: false
      }
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      makeSseResponse([
        'event: token\ndata: {"delta":"Scaled dot-product attention "}\n\n',
        'event: token\ndata: {"delta":"divides logits by sqrt(d_k) [C1]."}\n\n',
        `event: done\ndata: ${JSON.stringify(queryResult)}\n\n`
      ])
    );

    render(<ResearchChat indexedPaperCount={26} />);

    const input = screen.getByPlaceholderText(/ask a research question/i);
    await user.type(input, "What is scaled dot-product attention?");
    await user.click(screen.getByRole("button", { name: /ask/i }));

    const citationButton = await screen.findByRole("button", { name: "[C1]" });
    await user.click(citationButton);

    const drawer = await screen.findByRole("complementary", {
      name: "Citation Evidence Drawer"
    });
    expect(within(drawer).getByText("Attention Is All You Need")).toBeInTheDocument();
    expect(within(drawer).getByText("1706.03762")).toBeInTheDocument();
    expect(within(drawer).getByText("Page 4")).toBeInTheDocument();
    expect(within(drawer).getByText("3.2.1 Scaled Dot-Product Attention")).toBeInTheDocument();
    expect(
      within(drawer).getByText(
        "We compute the dot products of the query with all keys and divide each by sqrt(d_k)."
      )
    ).toBeInTheDocument();
    expect(within(drawer).getByText("Supported")).toBeInTheDocument();
  });

  it("ResearchChat falls back to /api/v1/query/ and renders abstention banner", async () => {
    const user = userEvent.setup();
    const abstainedResult: QueryResponse = {
      query: "What is the recipe for sourdough?",
      mode: "bm25",
      answer: "Insufficient evidence in the indexed papers to answer this question.",
      citations: [],
      abstained: true,
      stage_latencies_ms: { bm25: 3.2, end_to_end: 5.0 },
      input_tokens: 0,
      output_tokens: 0,
      model: null,
      provider: null,
      cache_hit: false,
      applied_filters: {},
      rewritten_query: "What is the recipe for sourdough?",
      verification: null
    };

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response("Not Found", { status: 404 }))
      .mockResolvedValueOnce(
        new Response(JSON.stringify(abstainedResult), {
          status: 200,
          headers: { "Content-Type": "application/json" }
        })
      );

    render(<ResearchChat indexedPaperCount={26} />);
    await user.type(screen.getByPlaceholderText(/ask a research question/i), "What is the recipe for sourdough?");
    await user.click(screen.getByRole("button", { name: /ask/i }));

    expect(await screen.findByText(/abstained/i)).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[1][0]).toBe("/api/v1/query/");
  });

  it("SystemSection toggles cold_start filter against /api/v1/telemetry/summary", async () => {
    const user = userEvent.setup();
    const coldTelemetry: TelemetrySummary = {
      ...TELEMETRY_SUMMARY,
      cold_start_filter: true,
      total_requests: 3
    };
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(coldTelemetry), {
        status: 200,
        headers: { "Content-Type": "application/json" }
      })
    );

    render(<SystemSection system={DASHBOARD_SUMMARY.system} windowHours={24} />);
    await user.click(screen.getByRole("button", { name: /cold start/i }));

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/telemetry/summary?window_hours=24&cold_start=true",
        expect.anything()
      );
    });
    expect(await screen.findByText("Cold-start filtered")).toBeInTheDocument();
  });

  it("renders Overview, Retrieval, Generation, and Cost sections preserving null vs zero", () => {
    const { rerender } = render(<OverviewSection overview={DASHBOARD_SUMMARY.overview} experiments={DASHBOARD_SUMMARY.experiments} />);
    expect(screen.getByText("1,420")).toBeInTheDocument();
    expect(screen.getByText("curated_verified: 44")).toBeInTheDocument();

    rerender(<RetrievalSection retrieval={DASHBOARD_SUMMARY.retrieval} />);
    expect(screen.getAllByText("hybrid_rerank_top10").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("N/A").length).toBeGreaterThanOrEqual(1);

    rerender(<GenerationSection generation={DASHBOARD_SUMMARY.generation} />);
    expect(screen.getByText(/HF quota exceeded/i)).toBeInTheDocument();
    expect(screen.getAllByText("0.0%").length).toBeGreaterThanOrEqual(1);

    rerender(<CostSection cost={DASHBOARD_SUMMARY.cost} experiments={DASHBOARD_SUMMARY.experiments} />);
    expect(screen.getAllByText("$0.0012").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("$0.0000").length).toBeGreaterThanOrEqual(1);
  });

  it("streamQuery throws ApiError without calling /api/v1/query/ when SSE closes without done", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        makeSseResponse(['event: token\ndata: {"delta":"Partial answer"}\n\n'])
      );
    const tokens: string[] = [];

    await expect(
      streamQuery(
        { query: "Test", mode: "hybrid_rerank", top_k: 5 },
        {
          onToken: (delta) => tokens.push(delta),
          onDone: vi.fn()
        }
      )
    ).rejects.toBeInstanceOf(ApiError);

    expect(tokens).toEqual(["Partial answer"]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe("/api/v1/query/stream");
  });

  it("RetrievalSection keys series by experiment_id and disambiguates duplicate config_id labels", () => {
    const model = buildRetrievalChartModel(
      [
        {
          experiment_id: "aaaaaaaa-1111-1111-1111-111111111111",
          name: "Dev Run",
          config_id: "hybrid_rerank_top10",
          dataset_version: "v1",
          dataset_split: "dev",
          status: "completed",
          retrieval_mode: "hybrid_rerank",
          metrics: { "recall@5": 0.4, "recall@10": 0.6, "recall@20": 0.7, "recall@50": 0.8 },
          created_at: "2026-12-28T10:00:00Z"
        },
        {
          experiment_id: "bbbbbbbb-2222-2222-2222-222222222222",
          name: "Test Run",
          config_id: "hybrid_rerank_top10",
          dataset_version: "v1",
          dataset_split: "test",
          status: "completed",
          retrieval_mode: "hybrid_rerank",
          metrics: { "recall@5": 0.55, "recall@10": 0.75, "recall@20": 0.85, "recall@50": 0.92 },
          created_at: "2026-12-28T11:00:00Z"
        }
      ],
      "recall"
    );

    expect(model.series).toHaveLength(2);
    expect(model.series[0].dataKey).toBe("aaaaaaaa-1111-1111-1111-111111111111");
    expect(model.series[1].dataKey).toBe("bbbbbbbb-2222-2222-2222-222222222222");
    expect(model.series[0].label).not.toBe(model.series[1].label);

    const k10Row = model.chartData.find((row) => row.k === "K=10");
    expect(k10Row?.["aaaaaaaa-1111-1111-1111-111111111111"]).toBe(0.6);
    expect(k10Row?.["bbbbbbbb-2222-2222-2222-222222222222"]).toBe(0.75);
  });

  it("SystemSection refetches active cold_start filter when windowHours or system.telemetry refreshes", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      const is168 = url.includes("window_hours=168");
      return new Response(
        JSON.stringify({
          ...TELEMETRY_SUMMARY,
          window_hours: is168 ? 168 : 24,
          cold_start_filter: true,
          total_requests: is168 ? 7 : 3
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    });

    const { rerender } = render(
      <SystemSection system={DASHBOARD_SUMMARY.system} windowHours={24} />
    );
    await user.click(screen.getByRole("button", { name: /cold start/i }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/telemetry/summary?window_hours=24&cold_start=true",
        expect.anything()
      );
    });

    rerender(<SystemSection system={DASHBOARD_SUMMARY.system} windowHours={168} />);
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/v1/telemetry/summary?window_hours=168&cold_start=true",
        expect.anything()
      );
    });

    const callsAfterWindow = fetchMock.mock.calls.length;
    const refreshedSystem = {
      ...DASHBOARD_SUMMARY.system,
      telemetry: { ...TELEMETRY_SUMMARY, generated_at: "2026-12-28T11:00:00Z" }
    };
    rerender(<SystemSection system={refreshedSystem} windowHours={168} />);
    await waitFor(() => {
      expect(fetchMock.mock.calls.length).toBeGreaterThan(callsAfterWindow);
    });
    expect(fetchMock.mock.calls[fetchMock.mock.calls.length - 1][0]).toBe(
      "/api/v1/telemetry/summary?window_hours=168&cold_start=true"
    );
  });

  it("ResearchChat shows Incomplete badge after mid-stream error, separates llm_ttft from stacked bar, and aborts on unmount", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeSseResponse([
        'event: token\ndata: {"delta":"Partial streamed text"}\n\n',
        'event: error\ndata: {"error_type":"LLMTimeoutError","detail":"Upstream timed out","status_code":504}\n\n'
      ])
    );

    render(<ResearchChat indexedPaperCount={26} />);
    await user.type(screen.getByPlaceholderText(/ask a research question/i), "Explain LoRA");
    await user.click(screen.getByRole("button", { name: /ask/i }));

    expect(await screen.findByText(/Upstream timed out/i)).toBeInTheDocument();
    expect(screen.getByText("Incomplete")).toBeInTheDocument();
    expect(screen.queryByText("Streaming…")).not.toBeInTheDocument();

    const completedResult: QueryResponse = {
      query: "Explain LoRA",
      mode: "hybrid_rerank",
      answer: "LoRA adapts low-rank matrices [C1].",
      citations: [],
      abstained: false,
      stage_latencies_ms: {
        query_embedding: 10.0,
        bm25: 5.0,
        llm_ttft: 90.0,
        llm_generation: 240.0,
        end_to_end: 255.0
      },
      input_tokens: 100,
      output_tokens: 20,
      model: "Qwen/Qwen2.5-7B-Instruct",
      provider: "huggingface",
      cache_hit: false,
      applied_filters: {},
      rewritten_query: "Explain LoRA",
      verification: null
    };
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      makeSseResponse([`event: done\ndata: ${JSON.stringify(completedResult)}\n\n`])
    );
    await user.click(screen.getByRole("button", { name: /ask/i }));

    const stageBar = await screen.findByTestId("stage-latency-bar");
    expect(within(stageBar).queryByTitle(/LLM TTFT/i)).not.toBeInTheDocument();
    expect(within(stageBar).getByTitle(/LLM Generation/i)).toBeInTheDocument();
    expect(screen.getByText(/TTFT:/i)).toBeInTheDocument();
    expect(screen.getByText("90.0 ms")).toBeInTheDocument();

    let capturedSignal: AbortSignal | undefined;
    vi.spyOn(globalThis, "fetch").mockImplementationOnce((_url, init) => {
      capturedSignal = init?.signal ?? undefined;
      return new Promise<Response>(() => {});
    });
    const unmountView = render(<ResearchChat indexedPaperCount={26} />);
    const inputs = screen.getAllByPlaceholderText(/ask a research question/i);
    await user.type(inputs[inputs.length - 1], "In-flight query");
    const buttons = screen.getAllByRole("button", { name: /ask/i });
    await user.click(buttons[buttons.length - 1]);
    await waitFor(() => {
      expect(capturedSignal).toBeDefined();
    });
    unmountView.unmount();
    expect(capturedSignal?.aborted).toBe(true);
  });

  it("GenerationSection falls back to by_experiment[0] when latest_experiment_id is absent", () => {
    render(
      <GenerationSection
        generation={{
          ...DASHBOARD_SUMMARY.generation,
          latest_experiment_id: "99999999-9999-9999-9999-999999999999",
          faithfulness: 0.11,
          ragas_error: "Top-level error",
          by_experiment: [
            {
              ...DASHBOARD_SUMMARY.generation.by_experiment[0],
              faithfulness: 0.88,
              ragas_error: "Fallback row error"
            }
          ]
        }}
      />
    );

    const select = screen.getByRole("combobox");
    expect(select).toHaveValue(DASHBOARD_SUMMARY.generation.by_experiment[0].experiment_id);
    expect(screen.getByText("0.880")).toBeInTheDocument();
    expect(screen.getByText("Fallback row error")).toBeInTheDocument();
  });
});
