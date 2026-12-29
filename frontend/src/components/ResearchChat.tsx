import { type FormEvent, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ExternalLink,
  Loader2,
  Send,
  SlidersHorizontal,
  X,
  XCircle
} from "lucide-react";
import { streamQuery } from "../api/client";
import {
  RETRIEVAL_MODE_LABELS,
  RETRIEVAL_MODES,
  type CitationSchema,
  type ClaimVerificationSchema,
  type QueryResponse,
  type RetrievalMode
} from "../types/api";
import { formatStageLabel, isFiniteNumber, sanitizeArxivId } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface ResearchChatProps {
  indexedPaperCount: number | null;
}

const TOP_K_OPTIONS = [3, 5, 10, 20, 50] as const;

const STAGE_BAR_COLORS = [
  "bg-sky-500",
  "bg-indigo-500",
  "bg-violet-500",
  "bg-teal-500",
  "bg-emerald-500",
  "bg-amber-500",
  "bg-rose-500"
];

function renderAnswerWithCitations(
  text: string,
  citationByMarker: Map<string, CitationSchema>,
  invalidMarkers: Set<string>,
  selectedMarker: string | null,
  onSelectMarker: (marker: string) => void
): ReactNode[] {
  const parts = text.split(/(\[C\d+\])/g);
  return parts.map((part, idx) => {
    if (!/^\[C\d+\]$/.test(part)) {
      return <span key={`${idx}-${part.slice(0, 12)}`}>{part}</span>;
    }
    const exists = citationByMarker.has(part);
    const isInvalid = invalidMarkers.has(part) || !exists;
    const isSelected = selectedMarker === part;
    return (
      <button
        key={`${idx}-${part}`}
        type="button"
        onClick={() => {
          if (exists) {
            onSelectMarker(part);
          }
        }}
        title={isInvalid ? "Unverified or missing citation" : `View source ${part}`}
        className={`mx-0.5 inline-flex items-center rounded border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold transition ${
          isInvalid
            ? "cursor-default border-rose-200 bg-rose-50 text-rose-700"
            : isSelected
              ? "border-indigo-700 bg-indigo-600 text-white shadow-sm"
              : "border-indigo-200 bg-indigo-50 text-indigo-700 hover:bg-indigo-100"
        }`}
      >
        {part}
      </button>
    );
  });
}

export function ResearchChat({ indexedPaperCount }: ResearchChatProps) {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [topK, setTopK] = useState<number>(10);
  const [showFilters, setShowFilters] = useState(false);
  const [categoryInput, setCategoryInput] = useState("");
  const [yearFromInput, setYearFromInput] = useState("");
  const [arxivIdInput, setArxivIdInput] = useState("");

  const [streamingText, setStreamingText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [selectedMarker, setSelectedMarker] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const citationByMarker = useMemo(() => {
    const map = new Map<string, CitationSchema>();
    for (const citation of result?.citations ?? []) {
      map.set(citation.marker, citation);
    }
    return map;
  }, [result]);

  const invalidMarkers = useMemo(() => {
    const set = new Set<string>();
    for (const claim of result?.verification?.claims ?? []) {
      for (const marker of claim.invalid_markers) {
        set.add(marker);
      }
    }
    return set;
  }, [result]);

  const activeCitation = selectedMarker ? citationByMarker.get(selectedMarker) ?? null : null;

  const claimsForActiveCitation = useMemo<ClaimVerificationSchema[]>(() => {
    if (!selectedMarker || !result?.verification) {
      return [];
    }
    return result.verification.claims.filter((claim) =>
      claim.cited_markers.includes(selectedMarker)
    );
  }, [selectedMarker, result]);

  const stageEntries = useMemo(() => {
    if (!result) {
      return [];
    }
    return Object.entries(result.stage_latencies_ms).filter(
      ([stage, val]) =>
        stage !== "end_to_end" && stage !== "llm_ttft" && isFiniteNumber(val) && val > 0
    ) as [string, number][];
  }, [result]);

  const ttftMs = useMemo(() => {
    const raw = result?.stage_latencies_ms["llm_ttft"];
    return isFiniteNumber(raw) && raw > 0 ? raw : null;
  }, [result]);

  const totalStageSum = useMemo(
    () => stageEntries.reduce((acc, [, val]) => acc + val, 0),
    [stageEntries]
  );

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) {
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    setResult(null);
    setStreamingText("");
    setSelectedMarker(null);

    const parsedYear = yearFromInput.trim() ? Number.parseInt(yearFromInput.trim(), 10) : null;
    const categoryFilter = categoryInput
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    const arxivFilter = arxivIdInput
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);

    try {
      await streamQuery(
        {
          query: trimmed,
          mode,
          top_k: topK,
          use_reranker: mode === "hybrid_rerank" || mode === "optimized",
          use_metadata_filter:
            mode === "optimized" ||
            categoryFilter.length > 0 ||
            parsedYear !== null ||
            arxivFilter.length > 0,
          use_query_expansion: mode === "optimized",
          category_filter: categoryFilter.length > 0 ? categoryFilter : null,
          year_from: parsedYear !== null && Number.isFinite(parsedYear) ? parsedYear : null,
          arxiv_id_filter: arxivFilter.length > 0 ? arxivFilter : null
        },
        {
          onToken: (delta) => {
            setStreamingText((prev) => prev + delta);
          },
          onDone: (finalResult) => {
            setResult(finalResult);
            setStreamingText(finalResult.answer);
          },
          signal: controller.signal
        }
      );
    } catch (err) {
      if (controller.signal.aborted) {
        return;
      }
      setError(err instanceof Error ? err.message : "Query failed");
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }

  const displayedAnswer = result ? result.answer : streamingText;
  const safeArxivHref = activeCitation ? sanitizeArxivId(activeCitation.arxiv_id) : null;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className={`space-y-5 ${activeCitation ? "lg:col-span-7" : "lg:col-span-12"}`}>
        <form
          onSubmit={(event) => void handleSubmit(event)}
          className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Research Q&amp;A</h2>
              <p className="text-xs text-slate-500">
                Grounded citation synthesis streamed over SSE with claim-level verification.
              </p>
            </div>
            {indexedPaperCount !== null ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
                <BookOpen className="h-3.5 w-3.5 text-slate-400" />
                {indexedPaperCount} papers indexed
              </span>
            ) : null}
          </div>

          <div className="mt-4 flex flex-col gap-3 sm:flex-row">
            <input
              type="text"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Ask a research question across indexed arXiv papers..."
              className="flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading || !query.trim()}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Searching…
                </>
              ) : (
                <>
                  <Send className="h-4 w-4" />
                  Ask
                </>
              )}
            </button>
          </div>

          <div className="mt-3 flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-slate-600">
              <span>Mode</span>
              <select
                value={mode}
                onChange={(event) => setMode(event.target.value as RetrievalMode)}
                className="rounded-md border border-slate-200 bg-white px-2 py-1 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
              >
                {RETRIEVAL_MODES.map((item) => (
                  <option key={item} value={item}>
                    {RETRIEVAL_MODE_LABELS[item]} ({item})
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5 text-slate-600">
              <span>Top K</span>
              <select
                value={topK}
                onChange={(event) => setTopK(Number.parseInt(event.target.value, 10))}
                className="rounded-md border border-slate-200 bg-white px-2 py-1 font-mono text-xs text-slate-800 focus:border-indigo-500 focus:outline-none"
              >
                {TOP_K_OPTIONS.map((k) => (
                  <option key={k} value={k}>
                    {k}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              onClick={() => setShowFilters((prev) => !prev)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-1 text-slate-600 hover:bg-slate-50"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Filters
            </button>
          </div>

          {showFilters ? (
            <div className="mt-3 grid grid-cols-1 gap-3 rounded-lg border border-slate-100 bg-slate-50 p-3 sm:grid-cols-3">
              <label className="text-xs text-slate-600">
                <div className="mb-1 font-medium">Categories (comma-separated)</div>
                <input
                  type="text"
                  value={categoryInput}
                  onChange={(event) => setCategoryInput(event.target.value)}
                  placeholder="cs.CL, cs.LG"
                  className="w-full rounded border border-slate-200 bg-white px-2 py-1 font-mono text-xs"
                />
              </label>
              <label className="text-xs text-slate-600">
                <div className="mb-1 font-medium">Year From</div>
                <input
                  type="number"
                  min={1900}
                  max={2100}
                  value={yearFromInput}
                  onChange={(event) => setYearFromInput(event.target.value)}
                  placeholder="2020"
                  className="w-full rounded border border-slate-200 bg-white px-2 py-1 font-mono text-xs"
                />
              </label>
              <label className="text-xs text-slate-600">
                <div className="mb-1 font-medium">arXiv IDs (comma-separated)</div>
                <input
                  type="text"
                  value={arxivIdInput}
                  onChange={(event) => setArxivIdInput(event.target.value)}
                  placeholder="1706.03762"
                  className="w-full rounded border border-slate-200 bg-white px-2 py-1 font-mono text-xs"
                />
              </label>
            </div>
          ) : null}
        </form>

        {error ? (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
          >
            <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <div className="font-semibold">Query failed</div>
              <div className="mt-0.5">{error}</div>
            </div>
          </div>
        ) : null}

        {result?.abstained ? (
          <div
            role="status"
            className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <div className="font-semibold">Model Abstained — Insufficient Evidence</div>
              <p className="mt-0.5 text-amber-800">
                Retrieved passages did not provide sufficient grounded support to answer this question confidently.
              </p>
            </div>
          </div>
        ) : null}

        {displayedAnswer ? (
          <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Answer</h3>
                {result ? (
                  <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-600">
                    {result.mode}
                  </span>
                ) : loading ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-700">
                    Streaming…
                  </span>
                ) : streamingText ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700">
                    Incomplete
                  </span>
                ) : null}
                {result?.cache_hit ? (
                  <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
                    Cache Hit
                  </span>
                ) : null}
              </div>
              {result ? (
                <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-500">
                  <span>
                    model: <span className="text-slate-700">{result.model ?? "N/A"}</span>
                  </span>
                  <span>
                    tokens: {result.input_tokens} in / {result.output_tokens} out
                  </span>
                  <span>
                    total:{" "}
                    <MetricValue
                      value={result.stage_latencies_ms["end_to_end"]}
                      format="ms"
                      decimals={1}
                    />
                  </span>
                </div>
              ) : null}
            </div>

            <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
              {renderAnswerWithCitations(
                displayedAnswer,
                citationByMarker,
                invalidMarkers,
                selectedMarker,
                (marker) => setSelectedMarker(marker)
              )}
            </div>

            {result && result.citations.length > 0 ? (
              <div className="border-t border-slate-100 pt-3">
                <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                  Citations ({result.citations.length})
                </div>
                <div className="mt-2 flex flex-wrap gap-2">
                  {result.citations.map((citation) => (
                    <button
                      key={citation.passage_id}
                      type="button"
                      onClick={() => setSelectedMarker(citation.marker)}
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-left text-xs transition ${
                        selectedMarker === citation.marker
                          ? "border-indigo-600 bg-indigo-50 text-indigo-900"
                          : "border-slate-200 bg-slate-50 text-slate-700 hover:border-indigo-300"
                      }`}
                    >
                      <span className="font-mono font-semibold text-indigo-700">
                        {citation.marker}
                      </span>
                      <span className="max-w-[200px] truncate">{citation.title}</span>
                      <span className="font-mono text-[10px] text-slate-500">
                        p.{citation.page_number}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : null}

            {result?.verification ? (
              <div className="border-t border-slate-100 pt-3">
                <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                  Claim Verification Summary
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                    <div className="text-[10px] text-slate-500">Citation Precision</div>
                    <div className="mt-0.5 text-sm font-semibold">
                      <MetricValue
                        value={result.verification.citation_precision}
                        format="percent"
                      />
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                    <div className="text-[10px] text-slate-500">Citation Coverage</div>
                    <div className="mt-0.5 text-sm font-semibold">
                      <MetricValue
                        value={result.verification.citation_coverage}
                        format="percent"
                      />
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                    <div className="text-[10px] text-slate-500">Citation Recall</div>
                    <div className="mt-0.5 text-sm font-semibold">
                      <MetricValue value={result.verification.citation_recall} format="percent" />
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                    <div className="text-[10px] text-slate-500">Unsupported Rate</div>
                    <div className="mt-0.5 text-sm font-semibold">
                      <MetricValue
                        value={result.verification.unsupported_claim_rate}
                        format="percent"
                      />
                    </div>
                  </div>
                </div>
              </div>
            ) : null}

            {result && (stageEntries.length > 0 || ttftMs !== null) ? (
              <div className="border-t border-slate-100 pt-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wide text-slate-500">
                  <span>Per-Stage Latency Breakdown</span>
                  <div className="flex flex-wrap items-center gap-3 normal-case">
                    {ttftMs !== null ? (
                      <span>
                        TTFT: <MetricValue value={ttftMs} format="ms" decimals={1} />
                      </span>
                    ) : null}
                    <span>
                      E2E:{" "}
                      <MetricValue value={result.stage_latencies_ms["end_to_end"]} format="ms" />
                    </span>
                  </div>
                </div>
                {stageEntries.length > 0 ? (
                  <>
                    <div
                      data-testid="stage-latency-bar"
                      className="mt-2 flex h-3 w-full overflow-hidden rounded-full bg-slate-100"
                    >
                      {stageEntries.map(([stage, val], idx) => (
                        <div
                          key={stage}
                          title={`${formatStageLabel(stage)}: ${val.toFixed(1)} ms`}
                          style={{ width: `${Math.max((val / totalStageSum) * 100, 2)}%` }}
                          className={STAGE_BAR_COLORS[idx % STAGE_BAR_COLORS.length]}
                        />
                      ))}
                    </div>
                    <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-600">
                      {stageEntries.map(([stage, val], idx) => (
                        <div key={stage} className="inline-flex items-center gap-1.5">
                          <span
                            className={`h-2 w-2 rounded-full ${
                              STAGE_BAR_COLORS[idx % STAGE_BAR_COLORS.length]
                            }`}
                          />
                          <span>{formatStageLabel(stage)}:</span>
                          <MetricValue value={val} format="ms" decimals={1} />
                        </div>
                      ))}
                    </div>
                  </>
                ) : null}
              </div>
            ) : null}
          </div>
        ) : null}
      </div>

      {activeCitation ? (
        <aside
          aria-label="Citation Evidence Drawer"
          className="rounded-xl border border-indigo-200 bg-white p-5 shadow-md lg:col-span-5"
        >
          <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <span className="inline-flex items-center rounded border border-indigo-200 bg-indigo-50 px-2 py-0.5 font-mono text-xs font-semibold text-indigo-700">
                {activeCitation.marker}
              </span>
              <h3 className="mt-2 text-sm font-semibold text-slate-900">
                {activeCitation.title}
              </h3>
            </div>
            <button
              type="button"
              aria-label="Close evidence drawer"
              onClick={() => setSelectedMarker(null)}
              className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-4 w-4" />
            </button>
          </div>

          <div className="mt-3 space-y-2 text-xs text-slate-600">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-medium text-slate-500">arXiv ID:</span>
              {safeArxivHref ? (
                <a
                  href={`https://arxiv.org/abs/${safeArxivHref}`}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono font-medium text-indigo-700 hover:underline"
                >
                  <span>{activeCitation.arxiv_id}</span>
                  <ExternalLink className="h-3 w-3" />
                </a>
              ) : (
                <span className="font-mono font-medium text-slate-800">
                  {activeCitation.arxiv_id}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              <span>Page {activeCitation.page_number}</span>
              <span className="font-medium text-slate-700">
                {activeCitation.section_title || "Untitled section"}
              </span>
            </div>
            <div className="font-mono text-[11px] text-slate-400">
              {activeCitation.passage_id}
            </div>
          </div>

          <div className="mt-4">
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
              Passage Excerpt
            </div>
            <blockquote className="mt-1.5 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs leading-relaxed text-slate-800">
              {activeCitation.excerpt}
            </blockquote>
          </div>

          {claimsForActiveCitation.length > 0 ? (
            <div className="mt-4 border-t border-slate-100 pt-3">
              <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                Claim-Level Verification
              </div>
              <div className="mt-2 space-y-2">
                {claimsForActiveCitation.map((claim, idx) => (
                  <div
                    key={`${idx}-${claim.claim_text.slice(0, 20)}`}
                    className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                          claim.supported
                            ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                            : "border-rose-200 bg-rose-50 text-rose-700"
                        }`}
                      >
                        {claim.supported ? (
                          <CheckCircle2 className="h-3 w-3" />
                        ) : (
                          <XCircle className="h-3 w-3" />
                        )}
                        {claim.supported ? "Supported" : "Unsupported"}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        Entailment:{" "}
                        <MetricValue
                          value={claim.entailment_score}
                          format="number"
                          decimals={2}
                        />
                      </span>
                    </div>
                    <p className="mt-1.5 text-slate-700">{claim.claim_text}</p>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </aside>
      ) : null}
    </div>
  );
}
