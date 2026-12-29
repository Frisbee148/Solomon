export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function formatStageLabel(stage: string): string {
  const map: Record<string, string> = {
    query_embedding: "Query Embedding",
    bm25: "BM25 Retrieval",
    vector: "Vector Search",
    fusion: "Fusion",
    rerank: "Cross-Encoder Rerank",
    context_construction: "Context Build",
    llm_ttft: "LLM TTFT",
    llm_generation: "LLM Generation",
    end_to_end: "End-to-End"
  };
  return map[stage] ?? stage.replace(/_/g, " ");
}

export function formatStatusClasses(status: string | null | undefined): string {
  switch (status) {
    case "completed":
      return "bg-emerald-50 text-emerald-700 border-emerald-200";
    case "partial":
      return "bg-amber-50 text-amber-700 border-amber-200";
    case "running":
    case "pending":
      return "bg-indigo-50 text-indigo-700 border-indigo-200";
    case "failed":
      return "bg-rose-50 text-rose-700 border-rose-200";
    default:
      return "bg-slate-100 text-slate-600 border-slate-200";
  }
}

export function readStringConfig(
  config: Record<string, unknown> | null | undefined,
  key: string
): string | null {
  if (!config) {
    return null;
  }
  const raw = config[key];
  return typeof raw === "string" && raw.trim() ? raw : null;
}

export function formatTimestamp(value: string | null | undefined): string {
  if (!value) {
    return "N/A";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit"
  });
}

export function sanitizeArxivId(arxivId: string): string | null {
  const trimmed = arxivId.trim();
  if (/^[0-9]{4}\.[0-9]{4,5}(v[0-9]+)?$/i.test(trimmed)) {
    return trimmed;
  }
  if (/^[a-z-]+(\.[a-z-]+)?\/[0-9]{7}(v[0-9]+)?$/i.test(trimmed)) {
    return trimmed;
  }
  return null;
}
