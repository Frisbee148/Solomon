export type RetrievalMode =
  | "bm25"
  | "dense"
  | "hybrid"
  | "hybrid_rrf"
  | "hybrid_rerank"
  | "optimized";

export const RETRIEVAL_MODES: readonly RetrievalMode[] = [
  "bm25",
  "dense",
  "hybrid",
  "hybrid_rrf",
  "hybrid_rerank",
  "optimized"
];

export const RETRIEVAL_MODE_LABELS: Record<RetrievalMode, string> = {
  bm25: "BM25",
  dense: "Dense",
  hybrid: "Hybrid (Linear)",
  hybrid_rrf: "Hybrid RRF",
  hybrid_rerank: "Hybrid Rerank",
  optimized: "Optimized"
};

export interface QueryRequest {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  candidate_k?: number;
  rrf_k?: number;
  alpha?: number;
  use_reranker?: boolean;
  use_metadata_filter?: boolean;
  use_query_expansion?: boolean;
  use_llm_rewrite?: boolean;
  category_filter?: string[] | null;
  year_from?: number | null;
  arxiv_id_filter?: string[] | null;
  max_tokens?: number;
  temperature?: number;
  timeout_s?: number | null;
  stream?: boolean;
}

export interface CitationSchema {
  marker: string;
  paper_id: string;
  arxiv_id: string;
  title: string;
  page_number: number;
  section_title: string;
  passage_id: string;
  excerpt: string;
}

export interface ClaimVerificationSchema {
  claim_text: string;
  cited_markers: string[];
  supported: boolean;
  entailment_score: number | null;
  invalid_markers: string[];
}

export interface CitationVerificationReportSchema {
  claims: ClaimVerificationSchema[];
  citations: CitationSchema[];
  citation_precision: number | null;
  citation_coverage: number | null;
  citation_recall: number | null;
  unsupported_claim_rate: number | null;
  abstained: boolean;
}

export interface QueryResponse {
  query: string;
  mode: RetrievalMode;
  answer: string;
  citations: CitationSchema[];
  abstained: boolean;
  stage_latencies_ms: Record<string, number | null>;
  input_tokens: number;
  output_tokens: number;
  model: string | null;
  provider: string | null;
  cache_hit: boolean;
  applied_filters: Record<string, unknown>;
  rewritten_query: string;
  verification: CitationVerificationReportSchema | null;
}

export interface PaperSummary {
  id: string;
  arxiv_id: string;
  title: string;
  abstract: string;
  authors: string[];
  categories: string[];
  published_at: string | null;
  pdf_url: string | null;
  content_hash: string | null;
  page_count: number;
  ingestion_status: "pending" | "processing" | "indexed" | "failed";
  error_message: string | null;
  retry_count: number;
  created_at: string;
  updated_at: string;
  chunk_count: number;
}

export interface PaperListResponse {
  items: PaperSummary[];
  total: number;
  page: number;
  page_size: number;
  corpus_version: number;
}

export interface LatencyPercentiles {
  p50: number | null;
  p95: number | null;
  p99: number | null;
  count: number;
}

export interface TokenTotals {
  input_tokens: number;
  output_tokens: number;
  embedding_tokens: number;
  total_tokens: number;
}

export interface CostSummary {
  total_cost_usd: number | null;
  cost_per_query_usd: number | null;
  estimated_cost_per_1k_queries_usd: number | null;
  priced_request_count: number;
  unpriced_request_count: number;
}

export interface ModeTelemetrySummary {
  request_count: number;
  cache_hit_rate: number | null;
  end_to_end_ms: LatencyPercentiles;
  ttft_ms: LatencyPercentiles;
  total_cost_usd: number | null;
  estimated_cost_per_1k_queries_usd: number | null;
}

export interface TelemetrySummary {
  window_hours: number;
  cold_start_filter: boolean | null;
  total_requests: number;
  rps: number;
  error_count: number;
  error_rate: number | null;
  timeout_count: number;
  timeout_rate: number | null;
  cache_hits: number;
  cache_hit_rate: number | null;
  cold_start_count: number;
  warm_count: number;
  end_to_end_ms: LatencyPercentiles;
  ttft_ms: LatencyPercentiles;
  cold_start_end_to_end_ms: LatencyPercentiles;
  warm_end_to_end_ms: LatencyPercentiles;
  stage_latencies_ms: Record<string, LatencyPercentiles>;
  by_mode: Record<string, ModeTelemetrySummary>;
  tokens: TokenTotals;
  cost: CostSummary;
  generated_at: string;
}

export interface ExperimentLatencyMetrics {
  end_to_end_ms?: LatencyPercentiles;
  ttft_ms?: LatencyPercentiles;
  stages_ms?: Record<string, LatencyPercentiles>;
}

export interface ExperimentCostMetrics {
  total_input_tokens?: number | null;
  total_output_tokens?: number | null;
  total_tokens?: number | null;
  total_cost_usd?: number | null;
  avg_cost_per_query_usd?: number | null;
  estimated_cost_per_1k_queries_usd?: number | null;
  priced_sample_count?: number;
  unpriced_sample_count?: number;
  sample_count?: number;
}

export interface ExperimentSampleResponse {
  id: string;
  experiment_id: string;
  sample_id: string;
  category: string;
  question: string;
  retrieved_passage_ids: string[];
  generated_answer: string | null;
  citations: Record<string, unknown>[] | null;
  abstained: boolean | null;
  metrics_json: Record<string, unknown> | null;
  stage_latencies_ms: Record<string, number | null> | null;
  input_tokens: number | null;
  output_tokens: number | null;
  estimated_cost_usd: number | null;
}

export interface ExperimentResponse {
  id: string;
  name: string;
  config_id: string;
  dataset_version: string;
  dataset_split: string;
  config_json: Record<string, unknown>;
  retrieval_metrics: Record<string, number | null> | null;
  generation_metrics: Record<string, unknown> | null;
  latency_metrics: ExperimentLatencyMetrics | null;
  cost_metrics: ExperimentCostMetrics | null;
  status: string;
  created_at: string;
  completed_at: string | null;
  sample_count: number;
  samples?: ExperimentSampleResponse[] | null;
}

export interface ExperimentListResponse {
  items: ExperimentResponse[];
  total: number;
  page: number;
  page_size: number;
}

export interface MetricDelta {
  value_a: number | null;
  value_b: number | null;
  absolute_delta: number | null;
  relative_delta: number | null;
}

export interface ExperimentComparisonSummary {
  id: string;
  name: string;
  config_id: string;
  dataset_version: string;
  dataset_split: string;
  status: string;
  config_json: Record<string, unknown>;
  created_at: string;
  completed_at: string | null;
}

export interface ExperimentComparison {
  experiment_a: ExperimentComparisonSummary;
  experiment_b: ExperimentComparisonSummary;
  retrieval: Record<string, MetricDelta>;
  generation: Record<string, MetricDelta>;
  latency: Record<string, MetricDelta>;
  cost: Record<string, MetricDelta>;
}

export interface DashboardOverview {
  total_papers: number;
  indexed_papers: number;
  failed_papers: number;
  total_chunks: number;
  corpus_version: number;
  total_experiments: number;
  completed_experiments: number;
  partial_experiments: number;
  total_queries_logged: number;
  latest_experiment_id: string | null;
  latest_experiment_name: string | null;
  latest_experiment_config_id: string | null;
  latest_experiment_status: string | null;
  latest_dataset_version: string | null;
  headline_metrics: Record<string, number | null>;
  label_status_counts: Record<string, number> | null;
}

export interface DashboardRetrievalModeMetrics {
  experiment_id: string;
  name: string;
  config_id: string;
  dataset_version: string;
  dataset_split: string;
  status: string;
  retrieval_mode: string | null;
  metrics: Record<string, number | null>;
  created_at: string;
}

export interface DashboardRetrievalSection {
  modes: DashboardRetrievalModeMetrics[];
  best_recall_at_10: number | null;
  best_ndcg_at_10: number | null;
  best_mrr_at_10: number | null;
  best_config_id: string | null;
}

export interface LabelProvenanceEntry {
  count: number;
  retrieval_metrics: Record<string, number | null>;
  generation_metrics: Record<string, number | null>;
}

export interface DashboardGenerationExperimentRow {
  experiment_id: string;
  name: string;
  config_id: string;
  retrieval_mode: string | null;
  status: string;
  faithfulness: number | null;
  answer_relevancy: number | null;
  answer_correctness: number | null;
  context_precision: number | null;
  context_recall: number | null;
  citation_precision: number | null;
  citation_coverage: number | null;
  citation_recall: number | null;
  unsupported_claim_rate: number | null;
  abstention_accuracy: number | null;
  multi_hop_accuracy: number | null;
  ragas_error: string | null;
}

export interface DashboardGenerationSection {
  latest_experiment_id: string | null;
  latest_config_id: string | null;
  faithfulness: number | null;
  answer_relevancy: number | null;
  answer_correctness: number | null;
  context_precision: number | null;
  context_recall: number | null;
  citation_precision: number | null;
  citation_coverage: number | null;
  citation_recall: number | null;
  unsupported_claim_rate: number | null;
  abstention_accuracy: number | null;
  multi_hop_accuracy: number | null;
  ragas_error: string | null;
  label_provenance: Record<string, LabelProvenanceEntry> | null;
  by_experiment: DashboardGenerationExperimentRow[];
}

export interface DashboardSystemSection {
  telemetry: TelemetrySummary;
  latest_experiment_latency: ExperimentLatencyMetrics | null;
}

export interface DashboardCostExperimentRow {
  experiment_id: string;
  name: string;
  config_id: string;
  retrieval_mode: string | null;
  total_cost_usd: number | null;
  avg_cost_per_query_usd: number | null;
  estimated_cost_per_1k_queries_usd: number | null;
  total_input_tokens: number | null;
  total_output_tokens: number | null;
}

export interface DashboardCostSection {
  live_cost: CostSummary;
  live_tokens: TokenTotals;
  experiment_total_cost_usd: number | null;
  experiment_avg_cost_per_query_usd: number | null;
  experiment_estimated_cost_per_1k_queries_usd: number | null;
  experiment_total_input_tokens: number | null;
  experiment_total_output_tokens: number | null;
  by_experiment: DashboardCostExperimentRow[];
}

export interface DashboardSummary {
  overview: DashboardOverview;
  retrieval: DashboardRetrievalSection;
  generation: DashboardGenerationSection;
  system: DashboardSystemSection;
  cost: DashboardCostSection;
  experiments: ExperimentResponse[];
  generated_at: string;
}

export type ColdStartFilter = "all" | "true" | "false";

export interface StreamErrorPayload {
  error_type: string;
  detail: string;
  status_code: number;
}
