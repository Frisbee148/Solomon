import { useState } from "react";
import { AlertTriangle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import type { DashboardGenerationSection } from "../types/api";
import { isFiniteNumber } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface GenerationSectionProps {
  generation: DashboardGenerationSection;
}

const RAGAS_KEYS = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "answer_relevancy", label: "Answer Relevancy" },
  { key: "answer_correctness", label: "Answer Correctness" },
  { key: "context_precision", label: "Context Precision" },
  { key: "context_recall", label: "Context Recall" }
] as const;

const CITATION_KEYS = [
  { key: "citation_precision", label: "Citation Precision", lowerIsBetter: false },
  { key: "citation_coverage", label: "Citation Coverage", lowerIsBetter: false },
  { key: "citation_recall", label: "Citation Recall", lowerIsBetter: false },
  { key: "unsupported_claim_rate", label: "Unsupported Claim Rate", lowerIsBetter: true },
  { key: "abstention_accuracy", label: "Abstention Accuracy", lowerIsBetter: false },
  { key: "multi_hop_accuracy", label: "Multi-Hop Accuracy", lowerIsBetter: false }
] as const;

export function GenerationSection({ generation }: GenerationSectionProps) {
  const [selectedExpId, setSelectedExpId] = useState<string>(
    generation.latest_experiment_id ?? generation.by_experiment[0]?.experiment_id ?? ""
  );

  const activeRow =
    generation.by_experiment.find((item) => item.experiment_id === selectedExpId) ??
    generation.by_experiment[0] ??
    null;

  const metricSource = activeRow ?? generation;
  const activeRagasError = activeRow ? activeRow.ragas_error : generation.ragas_error;

  const chartData = [
    ...RAGAS_KEYS.map((item) => ({
      metric: item.label,
      score: isFiniteNumber(metricSource[item.key]) ? metricSource[item.key] : null
    })),
    ...CITATION_KEYS.map((item) => ({
      metric: item.label,
      score: isFiniteNumber(metricSource[item.key]) ? metricSource[item.key] : null
    }))
  ].filter((entry) => entry.score !== null);

  const provenanceRows = Object.entries(generation.label_provenance ?? {});

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            RAGAS &amp; Research Citation Quality
          </h2>
          <p className="text-xs text-slate-500">
            Missing judge scores remain explicitly unmeasured (N/A) rather than zero.
          </p>
        </div>
        {generation.by_experiment.length > 0 ? (
          <label className="flex items-center gap-2 text-xs text-slate-600">
            <span>Experiment:</span>
            <select
              value={activeRow?.experiment_id ?? ""}
              onChange={(event) => setSelectedExpId(event.target.value)}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 shadow-sm focus:border-indigo-500 focus:outline-none"
            >
              {generation.by_experiment.map((row) => (
                <option key={row.experiment_id} value={row.experiment_id}>
                  {row.config_id} ({row.name})
                </option>
              ))}
            </select>
          </label>
        ) : null}
      </div>

      {activeRagasError ? (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <div className="font-semibold">RAGAS evaluation unavailable or partial</div>
            <div className="mt-0.5 font-mono text-[11px] text-amber-800">{activeRagasError}</div>
          </div>
        </div>
      ) : null}

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          RAGAS Metrics
        </h3>
        <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          {RAGAS_KEYS.map((item) => (
            <div key={item.key} className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] font-medium text-slate-500">{item.label}</div>
              <div className="mt-1.5 text-xl font-semibold text-slate-900">
                <MetricValue value={metricSource[item.key]} format="number" decimals={3} />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
          Research Citation &amp; Abstention Metrics
        </h3>
        <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {CITATION_KEYS.map((item) => (
            <div key={item.key} className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] font-medium text-slate-500">{item.label}</div>
              <div className="mt-1.5 text-xl font-semibold text-slate-900">
                <MetricValue value={metricSource[item.key]} format="percent" decimals={1} />
              </div>
              {item.lowerIsBetter ? (
                <div className="mt-0.5 text-[10px] text-slate-400">Lower is better</div>
              ) : null}
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <h3 className="text-sm font-semibold text-slate-900">Measured Generation Scores</h3>
        {chartData.length === 0 ? (
          <div className="py-10 text-center text-sm text-slate-500">
            No generation or citation scores measured yet for this experiment.
          </div>
        ) : (
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height={270}>
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 28 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="metric"
                  interval={0}
                  angle={-20}
                  textAnchor="end"
                  tick={{ fontSize: 11, fill: "#475569" }}
                />
                <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: "#475569" }} />
                <Tooltip
                  formatter={(value: unknown) =>
                    typeof value === "number" && Number.isFinite(value)
                      ? value.toFixed(4)
                      : "N/A"
                  }
                />
                <Bar dataKey="score" name="Score" fill="#0d9488" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>

      {provenanceRows.length > 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
          <div className="border-b border-slate-100 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">
              Breakdown by Label Provenance
            </h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Label Status</th>
                  <th className="px-4 py-2.5 font-medium">Samples</th>
                  <th className="px-4 py-2.5 font-medium">Recall@10</th>
                  <th className="px-4 py-2.5 font-medium">Faithfulness</th>
                  <th className="px-4 py-2.5 font-medium">Citation Precision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {provenanceRows.map(([status, entry]) => (
                  <tr key={status}>
                    <td className="px-4 py-3 font-mono font-medium text-slate-800">{status}</td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.count} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.retrieval_metrics["recall@10"]} format="number" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.generation_metrics["faithfulness"]} format="number" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue
                        value={entry.generation_metrics["citation_precision"]}
                        format="percent"
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </div>
  );
}
