import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowLeftRight,
  BarChart3,
  Coins,
  LayoutDashboard,
  MessageSquareText,
  RefreshCw,
  Sparkles
} from "lucide-react";
import { fetchDashboardSummary } from "./api/client";
import { ComparisonSection } from "./components/ComparisonSection";
import { CostSection } from "./components/CostSection";
import { GenerationSection } from "./components/GenerationSection";
import { OverviewSection } from "./components/OverviewSection";
import { ResearchChat } from "./components/ResearchChat";
import { RetrievalSection } from "./components/RetrievalSection";
import { SystemSection } from "./components/SystemSection";
import type { DashboardSummary } from "./types/api";
import { formatTimestamp } from "./utils/format";

type TabId = "chat" | "overview" | "retrieval" | "generation" | "system" | "cost" | "compare";

const TABS: readonly { id: TabId; label: string; icon: typeof MessageSquareText }[] = [
  { id: "chat", label: "Research Q&A", icon: MessageSquareText },
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "retrieval", label: "Retrieval", icon: BarChart3 },
  { id: "generation", label: "Generation", icon: Sparkles },
  { id: "system", label: "System", icon: Activity },
  { id: "cost", label: "Cost", icon: Coins },
  { id: "compare", label: "Compare", icon: ArrowLeftRight }
];

const WINDOW_OPTIONS = [1, 24, 168, 720] as const;

function resolveInitialTab(): TabId {
  const path = window.location.pathname.toLowerCase();
  if (path.includes("overview")) return "overview";
  if (path.includes("retrieval")) return "retrieval";
  if (path.includes("generation")) return "generation";
  if (path.includes("system")) return "system";
  if (path.includes("cost")) return "cost";
  if (path.includes("compare")) return "compare";
  return "chat";
}

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>(resolveInitialTab);
  const [windowHours, setWindowHours] = useState<number>(24);
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadSummary = useCallback(async (hours: number, signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDashboardSummary(hours, signal);
      setSummary(data);
    } catch (err) {
      if (signal?.aborted) {
        return;
      }
      setError(err instanceof Error ? err.message : "Unable to load dashboard summary");
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadSummary(windowHours, controller.signal);
    return () => {
      controller.abort();
    };
  }, [windowHours, loadSummary]);

  const isDashboardTab = activeTab !== "chat";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-center justify-between gap-3 py-3">
            <div className="flex items-center gap-3">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 font-mono text-sm font-bold text-white shadow-sm">
                S
              </div>
              <div>
                <div className="text-sm font-semibold tracking-tight text-slate-900">Solomon</div>
                <div className="text-[11px] text-slate-500">
                  Research RAG &amp; Evaluation Platform
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              {summary ? (
                <span className="hidden text-[11px] text-slate-400 md:inline">
                  Updated {formatTimestamp(summary.generated_at)}
                </span>
              ) : null}

              <select
                aria-label="Telemetry window"
                value={windowHours}
                onChange={(event) => setWindowHours(Number.parseInt(event.target.value, 10))}
                className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-700 shadow-sm focus:border-indigo-500 focus:outline-none"
              >
                {WINDOW_OPTIONS.map((hours) => (
                  <option key={hours} value={hours}>
                    {hours === 1 ? "1h" : hours === 24 ? "24h" : hours === 168 ? "7d" : "30d"}
                  </option>
                ))}
              </select>

              <button
                type="button"
                disabled={loading}
                onClick={() => void loadSummary(windowHours)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 shadow-sm transition hover:bg-slate-50 disabled:opacity-60"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
                Refresh
              </button>
            </div>
          </div>

          <nav aria-label="Primary" className="-mb-px flex gap-1 overflow-x-auto">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2.5 text-xs font-medium transition ${
                    isActive
                      ? "border-indigo-600 text-indigo-700"
                      : "border-transparent text-slate-500 hover:border-slate-300 hover:text-slate-800"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
        {error && isDashboardTab ? (
          <div
            role="alert"
            className="mb-6 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <div className="font-semibold">Failed to load dashboard data</div>
              <div className="mt-0.5">{error}</div>
            </div>
          </div>
        ) : null}

        {activeTab === "chat" ? (
          <ResearchChat indexedPaperCount={summary?.overview.indexed_papers ?? null} />
        ) : null}

        {isDashboardTab && !summary && loading ? (
          <div className="rounded-xl border border-slate-200 bg-white px-6 py-16 text-center text-sm text-slate-500 shadow-sm">
            Loading live metrics from PostgreSQL…
          </div>
        ) : null}

        {isDashboardTab && summary ? (
          <>
            {activeTab === "overview" ? (
              <OverviewSection overview={summary.overview} experiments={summary.experiments} />
            ) : null}
            {activeTab === "retrieval" ? (
              <RetrievalSection retrieval={summary.retrieval} />
            ) : null}
            {activeTab === "generation" ? (
              <GenerationSection generation={summary.generation} />
            ) : null}
            {activeTab === "system" ? (
              <SystemSection system={summary.system} windowHours={windowHours} />
            ) : null}
            {activeTab === "cost" ? (
              <CostSection cost={summary.cost} experiments={summary.experiments} />
            ) : null}
            {activeTab === "compare" ? (
              <ComparisonSection experiments={summary.experiments} />
            ) : null}
          </>
        ) : null}
      </main>
    </div>
  );
}
export default App;
