import { Database, FileText, FlaskConical, Layers } from "lucide-react";
import type { DashboardOverview, ExperimentResponse } from "../types/api";
import { formatStatusClasses, formatTimestamp, readStringConfig } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface OverviewSectionProps {
  overview: DashboardOverview;
  experiments: ExperimentResponse[];
}

const HEADLINE_SPECS: readonly {
  key: string;
  label: string;
  format: "number" | "percent";
  group: "retrieval" | "generation";
}[] = [
  { key: "recall@10", label: "Recall@10", format: "number", group: "retrieval" },
  { key: "mrr@10", label: "MRR@10", format: "number", group: "retrieval" },
  { key: "ndcg@10", label: "nDCG@10", format: "number", group: "retrieval" },
  { key: "faithfulness", label: "Faithfulness", format: "number", group: "generation" },
  {
    key: "citation_precision",
    label: "Citation Precision",
    format: "percent",
    group: "generation"
  },
  {
    key: "abstention_accuracy",
    label: "Abstention Accuracy",
    format: "percent",
    group: "generation"
  },
  {
    key: "multi_hop_accuracy",
    label: "Multi-Hop Accuracy",
    format: "percent",
    group: "generation"
  }
];

function provenanceBadgeClass(status: string): string {
  switch (status) {
    case "human_verified":
      return "border-emerald-200 bg-emerald-50 text-emerald-700";
    case "curated_verified":
      return "border-indigo-200 bg-indigo-50 text-indigo-700";
    case "unverified_generated":
      return "border-amber-200 bg-amber-50 text-amber-700";
    default:
      return "border-slate-200 bg-slate-100 text-slate-700";
  }
}

export function OverviewSection({ overview, experiments }: OverviewSectionProps) {
  const provenanceEntries = Object.entries(overview.label_status_counts ?? {});

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Indexed Papers</span>
            <FileText className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={overview.indexed_papers} format="integer" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Total: <MetricValue value={overview.total_papers} format="integer" /> · Failed:{" "}
            <MetricValue value={overview.failed_papers} format="integer" />
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Processed Chunks</span>
            <Layers className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={overview.total_chunks} format="integer" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Corpus version v{overview.corpus_version}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Logged Queries</span>
            <Database className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={overview.total_queries_logged} format="integer" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Persisted in query telemetry
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Experiments</span>
            <FlaskConical className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={overview.total_experiments} format="integer" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Completed: {overview.completed_experiments} · Partial: {overview.partial_experiments}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Headline Retrieval &amp; Generation Quality
              </h2>
              <p className="text-xs text-slate-500">
                Derived from the latest evaluated experiment stored in PostgreSQL
              </p>
            </div>
            {overview.latest_dataset_version ? (
              <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 font-mono text-[11px] font-medium text-slate-700">
                Dataset {overview.latest_dataset_version}
              </span>
            ) : null}
          </div>

          <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-4">
            {HEADLINE_SPECS.map((spec) => (
              <div
                key={spec.key}
                className="rounded-lg border border-slate-100 bg-slate-50/70 p-3"
              >
                <div className="text-[11px] font-medium text-slate-500">{spec.label}</div>
                <div className="mt-1.5 text-lg font-semibold text-slate-900">
                  <MetricValue
                    value={overview.headline_metrics[spec.key]}
                    format={spec.format}
                    decimals={spec.format === "percent" ? 1 : 3}
                  />
                </div>
                <div className="mt-0.5 text-[10px] uppercase tracking-wider text-slate-400">
                  {spec.group}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Latest Experiment</h2>
            {overview.latest_experiment_id ? (
              <div className="mt-3 space-y-2.5">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      {overview.latest_experiment_name ?? overview.latest_experiment_config_id}
                    </div>
                    <div className="font-mono text-xs text-slate-500">
                      {overview.latest_experiment_config_id}
                    </div>
                  </div>
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${formatStatusClasses(
                      overview.latest_experiment_status
                    )}`}
                  >
                    {overview.latest_experiment_status ?? "unknown"}
                  </span>
                </div>
                <div className="rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                  Dataset version:{" "}
                  <span className="font-mono font-medium text-slate-800">
                    {overview.latest_dataset_version ?? "N/A"}
                  </span>
                </div>
              </div>
            ) : (
              <p className="mt-3 text-sm text-slate-500">
                No experiments have been executed yet. Run the experiment runner to populate real evaluation metrics.
              </p>
            )}
          </div>

          <div className="mt-5 border-t border-slate-100 pt-4">
            <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
              Label Provenance
            </div>
            {provenanceEntries.length > 0 ? (
              <div className="mt-2 flex flex-wrap gap-2">
                {provenanceEntries.map(([labelStatus, count]) => (
                  <span
                    key={labelStatus}
                    className={`rounded-full border px-2.5 py-0.5 font-mono text-[11px] font-medium ${provenanceBadgeClass(
                      labelStatus
                    )}`}
                  >
                    {labelStatus}: {count}
                  </span>
                ))}
              </div>
            ) : (
              <p className="mt-1.5 text-xs text-slate-400">
                No provenance breakdown recorded on latest experiment.
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-5 py-3.5">
          <h2 className="text-sm font-semibold text-slate-900">Stored Experiments</h2>
        </div>
        {experiments.length === 0 ? (
          <div className="px-5 py-10 text-center text-sm text-slate-500">
            No evaluation experiments stored yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Name / Config</th>
                  <th className="px-4 py-2.5 font-medium">Mode</th>
                  <th className="px-4 py-2.5 font-medium">Dataset</th>
                  <th className="px-4 py-2.5 font-medium">Samples</th>
                  <th className="px-4 py-2.5 font-medium">Recall@10</th>
                  <th className="px-4 py-2.5 font-medium">Status</th>
                  <th className="px-4 py-2.5 font-medium">Created</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {experiments.map((exp) => (
                  <tr key={exp.id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-900">{exp.name}</div>
                      <div className="font-mono text-[11px] text-slate-500">{exp.config_id}</div>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-700">
                      {readStringConfig(exp.config_json, "retrieval_mode") ?? "N/A"}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-600">
                      {exp.dataset_version} ({exp.dataset_split})
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={exp.sample_count} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={exp.retrieval_metrics?.["recall@10"]} format="number" />
                    </td>
                    <td className="px-4 py-3">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${formatStatusClasses(
                          exp.status
                        )}`}
                      >
                        {exp.status}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-slate-500">{formatTimestamp(exp.created_at)}</td>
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
