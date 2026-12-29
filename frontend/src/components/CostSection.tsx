import { Coins, Cpu, DollarSign } from "lucide-react";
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
import type { DashboardCostSection, ExperimentResponse } from "../types/api";
import { isFiniteNumber, readStringConfig } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface CostSectionProps {
  cost: DashboardCostSection;
  experiments: ExperimentResponse[];
}

interface ModelAggregate {
  model: string;
  experimentCount: number;
  pricedCount: number;
  totalCostUsd: number | null;
  totalInputTokens: number | null;
  totalOutputTokens: number | null;
}

export function CostSection({ cost, experiments }: CostSectionProps) {
  const experimentById = new Map(experiments.map((exp) => [exp.id, exp]));

  const modelMap = new Map<string, ModelAggregate>();
  for (const row of cost.by_experiment) {
    const exp = experimentById.get(row.experiment_id);
    const modelName =
      readStringConfig(exp?.config_json, "llm_model") ?? "Unspecified / Retrieval-only";
    const existing = modelMap.get(modelName) ?? {
      model: modelName,
      experimentCount: 0,
      pricedCount: 0,
      totalCostUsd: null,
      totalInputTokens: null,
      totalOutputTokens: null
    };
    existing.experimentCount += 1;
    if (isFiniteNumber(row.total_cost_usd)) {
      existing.pricedCount += 1;
      existing.totalCostUsd = (existing.totalCostUsd ?? 0) + row.total_cost_usd;
    }
    if (isFiniteNumber(row.total_input_tokens)) {
      existing.totalInputTokens = (existing.totalInputTokens ?? 0) + row.total_input_tokens;
    }
    if (isFiniteNumber(row.total_output_tokens)) {
      existing.totalOutputTokens = (existing.totalOutputTokens ?? 0) + row.total_output_tokens;
    }
    modelMap.set(modelName, existing);
  }
  const byModel = Array.from(modelMap.values());

  const chartData = cost.by_experiment.map((row) => ({
    config: row.config_id,
    cost_per_1k: isFiniteNumber(row.estimated_cost_per_1k_queries_usd)
      ? row.estimated_cost_per_1k_queries_usd
      : null,
    input_tokens: isFiniteNumber(row.total_input_tokens) ? row.total_input_tokens : null,
    output_tokens: isFiniteNumber(row.total_output_tokens) ? row.total_output_tokens : null
  }));

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Live Cost / Query</span>
            <DollarSign className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={cost.live_cost.cost_per_query_usd} format="currency" decimals={4} />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Priced: {cost.live_cost.priced_request_count} · Unpriced:{" "}
            {cost.live_cost.unpriced_request_count}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Live Est. / 1k Queries</span>
            <Coins className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue
              value={cost.live_cost.estimated_cost_per_1k_queries_usd}
              format="currency"
              decimals={4}
            />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Total live:{" "}
            <MetricValue value={cost.live_cost.total_cost_usd} format="currency" decimals={4} />
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500">
            <span>Live Token Volume</span>
            <Cpu className="h-4 w-4 text-slate-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue value={cost.live_tokens.total_tokens} format="integer" />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            In: <MetricValue value={cost.live_tokens.input_tokens} format="integer" /> · Out:{" "}
            <MetricValue value={cost.live_tokens.output_tokens} format="integer" /> · Emb:{" "}
            <MetricValue value={cost.live_tokens.embedding_tokens} format="integer" />
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Latest Experiment Cost
          </div>
          <div className="mt-2 text-2xl font-semibold text-slate-900">
            <MetricValue
              value={cost.experiment_avg_cost_per_query_usd}
              format="currency"
              decimals={4}
            />
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Est./1k:{" "}
            <MetricValue
              value={cost.experiment_estimated_cost_per_1k_queries_usd}
              format="currency"
              decimals={4}
            />
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Estimated Cost per 1,000 Queries by Config (USD)
          </h3>
          {chartData.length === 0 ? (
            <div className="py-12 text-center text-sm text-slate-500">
              No experiment cost data recorded yet.
            </div>
          ) : (
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="config"
                    interval={0}
                    angle={-15}
                    textAnchor="end"
                    tick={{ fontSize: 11, fill: "#475569" }}
                  />
                  <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                  <Tooltip
                    formatter={(value: unknown) =>
                      typeof value === "number" && Number.isFinite(value)
                        ? `$${value.toFixed(4)}`
                        : "N/A"
                    }
                  />
                  <Bar
                    dataKey="cost_per_1k"
                    name="USD / 1k queries"
                    fill="#4f46e5"
                    radius={[3, 3, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Token Consumption by Experiment Config
          </h3>
          {chartData.length === 0 ? (
            <div className="py-12 text-center text-sm text-slate-500">
              No experiment token counts recorded yet.
            </div>
          ) : (
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="config"
                    interval={0}
                    angle={-15}
                    textAnchor="end"
                    tick={{ fontSize: 11, fill: "#475569" }}
                  />
                  <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                  <Tooltip
                    formatter={(value: unknown) =>
                      typeof value === "number" && Number.isFinite(value)
                        ? Math.round(value).toLocaleString("en-US")
                        : "N/A"
                    }
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar
                    dataKey="input_tokens"
                    name="Input tokens"
                    fill="#0284c7"
                    radius={[3, 3, 0, 0]}
                  />
                  <Bar
                    dataKey="output_tokens"
                    name="Output tokens"
                    fill="#0d9488"
                    radius={[3, 3, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {byModel.length > 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
          <div className="border-b border-slate-100 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">Breakdown by Model</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">LLM Model</th>
                  <th className="px-4 py-2.5 font-medium">Experiments (Priced)</th>
                  <th className="px-4 py-2.5 font-medium">Input Tokens</th>
                  <th className="px-4 py-2.5 font-medium">Output Tokens</th>
                  <th className="px-4 py-2.5 font-medium">Total Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {byModel.map((entry) => (
                  <tr key={entry.model}>
                    <td className="px-4 py-3 font-mono font-medium text-slate-900">
                      {entry.model}
                    </td>
                    <td className="px-4 py-3 text-slate-600">
                      {entry.experimentCount} ({entry.pricedCount} priced)
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.totalInputTokens} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.totalOutputTokens} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={entry.totalCostUsd} format="currency" decimals={4} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="border-b border-slate-100 px-5 py-3.5">
          <h3 className="text-sm font-semibold text-slate-900">
            Cost &amp; Tokens by Experiment Configuration
          </h3>
        </div>
        {cost.by_experiment.length === 0 ? (
          <div className="px-5 py-8 text-center text-sm text-slate-500">
            No experiment cost records stored yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Config</th>
                  <th className="px-4 py-2.5 font-medium">Mode</th>
                  <th className="px-4 py-2.5 font-medium">Input Tokens</th>
                  <th className="px-4 py-2.5 font-medium">Output Tokens</th>
                  <th className="px-4 py-2.5 font-medium">Cost / Query</th>
                  <th className="px-4 py-2.5 font-medium">Est. / 1k</th>
                  <th className="px-4 py-2.5 font-medium">Total Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {cost.by_experiment.map((row) => (
                  <tr key={row.experiment_id} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3">
                      <div className="font-mono font-medium text-slate-900">{row.config_id}</div>
                      <div className="text-[11px] text-slate-500">{row.name}</div>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-700">
                      {row.retrieval_mode ?? <MetricValue value={null} />}
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={row.total_input_tokens} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={row.total_output_tokens} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue
                        value={row.avg_cost_per_query_usd}
                        format="currency"
                        decimals={4}
                      />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue
                        value={row.estimated_cost_per_1k_queries_usd}
                        format="currency"
                        decimals={4}
                      />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={row.total_cost_usd} format="currency" decimals={4} />
                    </td>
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
