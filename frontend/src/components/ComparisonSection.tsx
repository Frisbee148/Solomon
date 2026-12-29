import { useEffect, useState } from "react";
import { AlertCircle, ArrowLeftRight } from "lucide-react";
import { fetchExperimentComparison } from "../api/client";
import type { ExperimentComparison, ExperimentResponse, MetricDelta } from "../types/api";
import { formatStatusClasses, readStringConfig } from "../utils/format";
import { MetricValue, type DeltaPolarity, type MetricFormat } from "./MetricValue";

interface ComparisonSectionProps {
  experiments: ExperimentResponse[];
}

function isCurrencyCostKey(key: string): boolean {
  return key.includes("usd");
}

function isTokenCostKey(key: string): boolean {
  return key.includes("tokens");
}

function polarityForMetric(
  section: "retrieval" | "generation" | "latency" | "cost",
  key: string
): DeltaPolarity {
  if (section === "latency" || section === "cost") {
    return "lower";
  }
  if (section === "generation" && key === "unsupported_claim_rate") {
    return "lower";
  }
  return "higher";
}

function formatForMetric(
  section: "retrieval" | "generation" | "latency" | "cost",
  key: string
): { valueFormat: MetricFormat; decimals: number; currencyPrefix?: boolean; msSuffix?: boolean } {
  if (section === "latency") {
    return { valueFormat: "ms", decimals: 1, msSuffix: true };
  }
  if (section === "cost") {
    if (isCurrencyCostKey(key)) {
      return { valueFormat: "currency", decimals: 4, currencyPrefix: true };
    }
    if (isTokenCostKey(key)) {
      return { valueFormat: "integer", decimals: 0 };
    }
  }
  return { valueFormat: "number", decimals: 3 };
}

function DeltaTable({
  title,
  section,
  metrics,
  labelA,
  labelB
}: {
  title: string;
  section: "retrieval" | "generation" | "latency" | "cost";
  metrics: Record<string, MetricDelta>;
  labelA: string;
  labelB: string;
}) {
  const entries = Object.entries(metrics);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
      <div className="border-b border-slate-100 px-5 py-3">
        <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
      </div>
      {entries.length === 0 ? (
        <div className="px-5 py-6 text-xs text-slate-500">
          No metrics recorded in this category for either experiment.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-4 py-2.5 font-medium">Metric</th>
                <th className="px-4 py-2.5 font-medium">A: {labelA}</th>
                <th className="px-4 py-2.5 font-medium">B: {labelB}</th>
                <th className="px-4 py-2.5 font-medium">Absolute Delta (B − A)</th>
                <th className="px-4 py-2.5 font-medium">Relative Delta</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {entries.map(([key, delta]) => {
                const fmt = formatForMetric(section, key);
                const polarity = polarityForMetric(section, key);
                return (
                  <tr key={key} className="hover:bg-slate-50/70">
                    <td className="px-4 py-2.5 font-mono font-medium text-slate-800">{key}</td>
                    <td className="px-4 py-2.5">
                      <MetricValue
                        value={delta.value_a}
                        format={fmt.valueFormat}
                        decimals={fmt.decimals}
                      />
                    </td>
                    <td className="px-4 py-2.5">
                      <MetricValue
                        value={delta.value_b}
                        format={fmt.valueFormat}
                        decimals={fmt.decimals}
                      />
                    </td>
                    <td className="px-4 py-2.5">
                      <MetricValue
                        value={delta.absolute_delta}
                        format="delta"
                        decimals={fmt.decimals}
                        polarity={polarity}
                        currencyPrefix={fmt.currencyPrefix}
                        msSuffix={fmt.msSuffix}
                      />
                    </td>
                    <td className="px-4 py-2.5">
                      <MetricValue
                        value={delta.relative_delta}
                        format="relative_delta"
                        decimals={1}
                        polarity={polarity}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function ComparisonSection({ experiments }: ComparisonSectionProps) {
  const [expAId, setExpAId] = useState<string>(experiments[1]?.id ?? experiments[0]?.id ?? "");
  const [expBId, setExpBId] = useState<string>(experiments[0]?.id ?? "");
  const [comparison, setComparison] = useState<ExperimentComparison | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (experiments.length === 0) {
      return;
    }
    const ids = new Set(experiments.map((exp) => exp.id));
    if (!ids.has(expAId)) {
      setExpAId(experiments[1]?.id ?? experiments[0].id);
    }
    if (!ids.has(expBId)) {
      setExpBId(experiments[0].id);
    }
  }, [experiments, expAId, expBId]);

  useEffect(() => {
    if (!expAId || !expBId) {
      setComparison(null);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    void fetchExperimentComparison(expAId, expBId, controller.signal)
      .then((result) => {
        setComparison(result);
      })
      .catch((err) => {
        if (controller.signal.aborted) {
          return;
        }
        setError(err instanceof Error ? err.message : "Failed to compare experiments");
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });
    return () => {
      controller.abort();
    };
  }, [expAId, expBId]);

  if (experiments.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white px-6 py-12 text-center shadow-sm">
        <ArrowLeftRight className="mx-auto h-8 w-8 text-slate-300" />
        <h2 className="mt-3 text-sm font-semibold text-slate-900">
          No Stored Experiments to Compare
        </h2>
        <p className="mt-1 text-xs text-slate-500">
          Run at least two experiments to compute real side-by-side deltas via /api/v1/experiments/compare.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Side-by-Side Experiment Comparison
            </h2>
            <p className="text-xs text-slate-500">
              Fetches live deltas from <code className="font-mono">/api/v1/experiments/compare</code>. Unmeasured or zero-baseline relative deltas show N/A.
            </p>
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <label className="text-xs text-slate-600">
              <div className="mb-1 font-medium">Experiment A (Baseline)</div>
              <select
                value={expAId}
                onChange={(event) => setExpAId(event.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs text-slate-800 shadow-sm focus:border-indigo-500 focus:outline-none"
              >
                {experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.config_id} — {exp.name}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-xs text-slate-600">
              <div className="mb-1 font-medium">Experiment B (Candidate)</div>
              <select
                value={expBId}
                onChange={(event) => setExpBId(event.target.value)}
                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-mono text-xs text-slate-800 shadow-sm focus:border-indigo-500 focus:outline-none"
              >
                {experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.config_id} — {exp.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>
      </div>

      {error ? (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      ) : null}

      {loading && !comparison ? (
        <div className="rounded-xl border border-slate-200 bg-white px-5 py-10 text-center text-sm text-slate-500">
          Loading comparison metrics…
        </div>
      ) : null}

      {comparison ? (
        <>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[
              { tag: "Experiment A (Baseline)", summary: comparison.experiment_a },
              { tag: "Experiment B (Candidate)", summary: comparison.experiment_b }
            ].map(({ tag, summary }) => (
              <div key={tag} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                    {tag}
                  </span>
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${formatStatusClasses(
                      summary.status
                    )}`}
                  >
                    {summary.status}
                  </span>
                </div>
                <div className="mt-1.5 text-sm font-semibold text-slate-900">{summary.name}</div>
                <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-slate-600">
                  <span>config: {summary.config_id}</span>
                  <span>
                    mode: {readStringConfig(summary.config_json, "retrieval_mode") ?? "N/A"}
                  </span>
                  <span>
                    dataset: {summary.dataset_version}/{summary.dataset_split}
                  </span>
                  <span>
                    model: {readStringConfig(summary.config_json, "llm_model") ?? "N/A"}
                  </span>
                </div>
              </div>
            ))}
          </div>

          <DeltaTable
            title="Retrieval Metrics"
            section="retrieval"
            metrics={comparison.retrieval}
            labelA={comparison.experiment_a.config_id}
            labelB={comparison.experiment_b.config_id}
          />
          <DeltaTable
            title="Generation & Citation Metrics"
            section="generation"
            metrics={comparison.generation}
            labelA={comparison.experiment_a.config_id}
            labelB={comparison.experiment_b.config_id}
          />
          <DeltaTable
            title="Latency Percentiles (ms)"
            section="latency"
            metrics={comparison.latency}
            labelA={comparison.experiment_a.config_id}
            labelB={comparison.experiment_b.config_id}
          />
          <DeltaTable
            title="Token & Cost Metrics"
            section="cost"
            metrics={comparison.cost}
            labelA={comparison.experiment_a.config_id}
            labelB={comparison.experiment_b.config_id}
          />
        </>
      ) : null}
    </div>
  );
}
