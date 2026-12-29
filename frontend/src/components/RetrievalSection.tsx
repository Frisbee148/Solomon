import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import type { DashboardRetrievalModeMetrics, DashboardRetrievalSection } from "../types/api";
import { isFiniteNumber } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface RetrievalSectionProps {
  retrieval: DashboardRetrievalSection;
}

const METRIC_FAMILIES = [
  { key: "recall", label: "Recall@K" },
  { key: "precision", label: "Precision@K" },
  { key: "hit_rate", label: "HitRate@K" },
  { key: "mrr", label: "MRR@K" },
  { key: "ndcg", label: "nDCG@K" },
  { key: "map", label: "MAP@K" }
] as const;

export type RetrievalMetricFamily = (typeof METRIC_FAMILIES)[number]["key"];

export interface RetrievalSeriesDescriptor {
  dataKey: string;
  label: string;
}

export function buildRetrievalChartModel(
  modes: DashboardRetrievalModeMetrics[],
  selectedFamily: RetrievalMetricFamily
): {
  chartData: Record<string, string | number | null>[];
  series: RetrievalSeriesDescriptor[];
} {
  const configCounts = new Map<string, number>();
  for (const mode of modes) {
    configCounts.set(mode.config_id, (configCounts.get(mode.config_id) ?? 0) + 1);
  }

  const series: RetrievalSeriesDescriptor[] = modes.map((mode) => {
    const isDuplicate = (configCounts.get(mode.config_id) ?? 0) > 1;
    const label = isDuplicate
      ? `${mode.config_id} (${mode.dataset_split} · ${mode.experiment_id.slice(0, 6)})`
      : mode.config_id;
    return {
      dataKey: mode.experiment_id,
      label
    };
  });

  const chartData = KS.map((k) => {
    const row: Record<string, string | number | null> = { k: `K=${k}` };
    for (const mode of modes) {
      const raw = mode.metrics[`${selectedFamily}@${k}`];
      row[mode.experiment_id] = isFiniteNumber(raw) ? raw : null;
    }
    return row;
  });

  return { chartData, series };
}

const KS = [5, 10, 20, 50] as const;

const SERIES_COLORS = [
  "#4f46e5",
  "#0d9488",
  "#0284c7",
  "#d97706",
  "#7c3aed",
  "#e11d48",
  "#475569"
];

export function RetrievalSection({ retrieval }: RetrievalSectionProps) {
  const [selectedFamily, setSelectedFamily] =
    useState<(typeof METRIC_FAMILIES)[number]["key"]>("recall");

  const modes = retrieval.modes;
  const { chartData, series } = buildRetrievalChartModel(modes, selectedFamily);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Best Recall@10
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-slate-900">
            <MetricValue value={retrieval.best_recall_at_10} format="number" />
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Best nDCG@10
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-slate-900">
            <MetricValue value={retrieval.best_ndcg_at_10} format="number" />
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Best MRR@10
          </div>
          <div className="mt-1.5 text-2xl font-semibold text-slate-900">
            <MetricValue value={retrieval.best_mrr_at_10} format="number" />
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Top Config
          </div>
          <div className="mt-2 font-mono text-sm font-semibold text-indigo-700">
            {retrieval.best_config_id ?? (
              <MetricValue value={null} />
            )}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Retrieval Metrics Across K = 5, 10, 20, 50
            </h2>
            <p className="text-xs text-slate-500">
              Unmeasured values remain null and are omitted rather than plotted as zero.
            </p>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {METRIC_FAMILIES.map((family) => (
              <button
                key={family.key}
                type="button"
                onClick={() => setSelectedFamily(family.key)}
                className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition ${
                  selectedFamily === family.key
                    ? "border-indigo-600 bg-indigo-600 text-white"
                    : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                {family.label}
              </button>
            ))}
          </div>
        </div>

        {modes.length === 0 ? (
          <div className="py-12 text-center text-sm text-slate-500">
            No retrieval evaluation runs available yet.
          </div>
        ) : (
          <div className="mt-4 h-80 w-full">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="k" tick={{ fontSize: 12, fill: "#475569" }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#475569" }} />
                <Tooltip
                  formatter={(value: unknown) =>
                    typeof value === "number" && Number.isFinite(value)
                      ? value.toFixed(4)
                      : "N/A"
                  }
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                {series.map((entry, idx) => (
                  <Bar
                    key={entry.dataKey}
                    dataKey={entry.dataKey}
                    name={entry.label}
                    fill={SERIES_COLORS[idx % SERIES_COLORS.length]}
                    radius={[3, 3, 0, 0]}
                  />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">
            Full Retrieval Metrics Table ({METRIC_FAMILIES.find((f) => f.key === selectedFamily)?.label})
          </h2>
        </div>
        {modes.length === 0 ? (
          <div className="px-5 py-8 text-center text-sm text-slate-500">
            Run experiments across retrieval modes to compare K-cutoffs here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Config</th>
                  <th className="px-4 py-2.5 font-medium">Mode</th>
                  <th className="px-4 py-2.5 font-medium">Split</th>
                  {KS.map((k) => (
                    <th key={k} className="px-4 py-2.5 font-medium">
                      {selectedFamily}@{k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modes.map((mode) => (
                  <tr key={mode.experiment_id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="font-mono font-medium text-slate-900">{mode.config_id}</div>
                      <div className="text-[11px] text-slate-500">{mode.name}</div>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-700">
                      {mode.retrieval_mode ?? <MetricValue value={null} />}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-600">
                      {mode.dataset_version}/{mode.dataset_split}
                    </td>
                    {KS.map((k) => (
                      <td key={k} className="px-4 py-3">
                        <MetricValue
                          value={mode.metrics[`${selectedFamily}@${k}`]}
                          format="number"
                          decimals={3}
                        />
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
