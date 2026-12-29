import { useEffect, useRef, useState } from "react";
import { Activity, AlertCircle, Clock, Flame, Zap } from "lucide-react";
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
import { fetchTelemetrySummary } from "../api/client";
import type { ColdStartFilter, DashboardSystemSection, TelemetrySummary } from "../types/api";
import { formatStageLabel, isFiniteNumber } from "../utils/format";
import { MetricValue } from "./MetricValue";

interface SystemSectionProps {
  system: DashboardSystemSection;
  windowHours: number;
}

const COLD_START_OPTIONS: readonly { value: ColdStartFilter; label: string }[] = [
  { value: "all", label: "All requests" },
  { value: "true", label: "Cold start" },
  { value: "false", label: "Warm only" }
];

export function SystemSection({ system, windowHours }: SystemSectionProps) {
  const [coldFilter, setColdFilter] = useState<ColdStartFilter>("all");
  const [telemetry, setTelemetry] = useState<TelemetrySummary>(system.telemetry);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (coldFilter === "all") {
      setTelemetry(system.telemetry);
      setError(null);
    }
  }, [system.telemetry, coldFilter]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  async function handleFilterChange(next: ColdStartFilter): Promise<void> {
    setColdFilter(next);
    setError(null);
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setLoading(true);
    try {
      const updated = await fetchTelemetrySummary(windowHours, next, controller.signal);
      setTelemetry(updated);
    } catch (err) {
      if (controller.signal.aborted) {
        return;
      }
      setError(err instanceof Error ? err.message : "Failed to load telemetry");
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  }

  const summaryLatencyData = [
    {
      name: "End-to-End",
      p50: isFiniteNumber(telemetry.end_to_end_ms.p50) ? telemetry.end_to_end_ms.p50 : null,
      p95: isFiniteNumber(telemetry.end_to_end_ms.p95) ? telemetry.end_to_end_ms.p95 : null,
      p99: isFiniteNumber(telemetry.end_to_end_ms.p99) ? telemetry.end_to_end_ms.p99 : null
    },
    {
      name: "TTFT",
      p50: isFiniteNumber(telemetry.ttft_ms.p50) ? telemetry.ttft_ms.p50 : null,
      p95: isFiniteNumber(telemetry.ttft_ms.p95) ? telemetry.ttft_ms.p95 : null,
      p99: isFiniteNumber(telemetry.ttft_ms.p99) ? telemetry.ttft_ms.p99 : null
    },
    {
      name: "Cold E2E",
      p50: isFiniteNumber(telemetry.cold_start_end_to_end_ms.p50)
        ? telemetry.cold_start_end_to_end_ms.p50
        : null,
      p95: isFiniteNumber(telemetry.cold_start_end_to_end_ms.p95)
        ? telemetry.cold_start_end_to_end_ms.p95
        : null,
      p99: isFiniteNumber(telemetry.cold_start_end_to_end_ms.p99)
        ? telemetry.cold_start_end_to_end_ms.p99
        : null
    },
    {
      name: "Warm E2E",
      p50: isFiniteNumber(telemetry.warm_end_to_end_ms.p50)
        ? telemetry.warm_end_to_end_ms.p50
        : null,
      p95: isFiniteNumber(telemetry.warm_end_to_end_ms.p95)
        ? telemetry.warm_end_to_end_ms.p95
        : null,
      p99: isFiniteNumber(telemetry.warm_end_to_end_ms.p99)
        ? telemetry.warm_end_to_end_ms.p99
        : null
    }
  ];

  const stageRows = Object.entries(telemetry.stage_latencies_ms).map(([stage, pct]) => ({
    stage,
    label: formatStageLabel(stage),
    p50: isFiniteNumber(pct.p50) ? pct.p50 : null,
    p95: isFiniteNumber(pct.p95) ? pct.p95 : null,
    p99: isFiniteNumber(pct.p99) ? pct.p99 : null,
    count: pct.count
  }));

  const modeRows = Object.entries(telemetry.by_mode);
  const expLatency = system.latest_experiment_latency;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            System Latency, Throughput &amp; Reliability
          </h2>
          <p className="text-xs text-slate-500">
            Percentiles (P50 / P95 / P99) are computed independently over raw samples, never summed across stages.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {telemetry.cold_start_filter === true ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700">
              <Flame className="h-3 w-3" />
              Cold-start filtered
            </span>
          ) : telemetry.cold_start_filter === false ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700">
              <Zap className="h-3 w-3" />
              Warm filtered
            </span>
          ) : null}

          <div className="inline-flex rounded-lg border border-slate-200 bg-white p-0.5 shadow-sm">
            {COLD_START_OPTIONS.map((option) => (
              <button
                key={option.value}
                type="button"
                disabled={loading}
                onClick={() => void handleFilterChange(option.value)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                  coldFilter === option.value
                    ? "bg-slate-900 text-white"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {option.label}
              </button>
            ))}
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

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-6">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wide text-slate-500">
            <span>Requests</span>
            <Activity className="h-3.5 w-3.5 text-slate-400" />
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.total_requests} format="integer" />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Window: {telemetry.window_hours}h
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Throughput
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.rps} format="number" decimals={3} />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">req / sec</div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Cache Hit Rate
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.cache_hit_rate} format="percent" />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {telemetry.cache_hits} hits
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Error Rate
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.error_rate} format="percent" />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {telemetry.error_count} errors
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between text-[11px] font-medium uppercase tracking-wide text-slate-500">
            <span>Timeout Rate</span>
            <Clock className="h-3.5 w-3.5 text-slate-400" />
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.timeout_rate} format="percent" />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {telemetry.timeout_count} timeouts
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <div className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Cold / Warm
          </div>
          <div className="mt-1.5 text-xl font-semibold text-slate-900">
            <MetricValue value={telemetry.cold_start_count} format="integer" />
            <span className="mx-1 text-slate-300">/</span>
            <MetricValue value={telemetry.warm_count} format="integer" />
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">observed calls</div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            End-to-End, TTFT &amp; Cold vs Warm Latency (ms)
          </h3>
          <div className="mt-4 h-72 w-full">
            <ResponsiveContainer width="100%" height={270}>
              <BarChart data={summaryLatencyData} margin={{ top: 8, right: 12, left: 0, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: "#475569" }} />
                <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                <Tooltip
                  formatter={(value: unknown) =>
                    typeof value === "number" && Number.isFinite(value)
                      ? `${value.toFixed(1)} ms`
                      : "N/A"
                  }
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="p50" name="P50" fill="#0d9488" radius={[3, 3, 0, 0]} />
                <Bar dataKey="p95" name="P95" fill="#4f46e5" radius={[3, 3, 0, 0]} />
                <Bar dataKey="p99" name="P99" fill="#e11d48" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Independent Per-Stage Latency Percentiles (ms)
          </h3>
          {stageRows.length === 0 ? (
            <div className="py-12 text-center text-sm text-slate-500">
              No executed stage latencies recorded in this window.
            </div>
          ) : (
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height={270}>
                <BarChart data={stageRows} margin={{ top: 8, right: 12, left: 0, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="label"
                    interval={0}
                    angle={-20}
                    textAnchor="end"
                    tick={{ fontSize: 10, fill: "#475569" }}
                  />
                  <YAxis tick={{ fontSize: 12, fill: "#475569" }} />
                  <Tooltip
                    formatter={(value: unknown) =>
                      typeof value === "number" && Number.isFinite(value)
                        ? `${value.toFixed(1)} ms`
                        : "N/A"
                    }
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Bar dataKey="p50" name="P50" fill="#0284c7" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="p95" name="P95" fill="#6366f1" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="p99" name="P99" fill="#be123c" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {modeRows.length > 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
          <div className="border-b border-slate-100 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">Live Telemetry by Retrieval Mode</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Mode</th>
                  <th className="px-4 py-2.5 font-medium">Requests</th>
                  <th className="px-4 py-2.5 font-medium">Cache Hit</th>
                  <th className="px-4 py-2.5 font-medium">E2E P50</th>
                  <th className="px-4 py-2.5 font-medium">E2E P95</th>
                  <th className="px-4 py-2.5 font-medium">E2E P99</th>
                  <th className="px-4 py-2.5 font-medium">TTFT P50</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {modeRows.map(([mode, stats]) => (
                  <tr key={mode} className="hover:bg-slate-50/70">
                    <td className="px-4 py-3 font-mono font-medium text-slate-900">{mode}</td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.request_count} format="integer" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.cache_hit_rate} format="percent" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.end_to_end_ms.p50} format="ms" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.end_to_end_ms.p95} format="ms" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.end_to_end_ms.p99} format="ms" />
                    </td>
                    <td className="px-4 py-3">
                      <MetricValue value={stats.ttft_ms.p50} format="ms" />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}

      {expLatency?.end_to_end_ms ? (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="text-sm font-semibold text-slate-900">
            Latest Experiment Latency Summary
          </h3>
          <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] text-slate-500">E2E P50</div>
              <div className="mt-1 text-base font-semibold">
                <MetricValue value={expLatency.end_to_end_ms.p50} format="ms" />
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] text-slate-500">E2E P95</div>
              <div className="mt-1 text-base font-semibold">
                <MetricValue value={expLatency.end_to_end_ms.p95} format="ms" />
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] text-slate-500">TTFT P50</div>
              <div className="mt-1 text-base font-semibold">
                <MetricValue value={expLatency.ttft_ms?.p50} format="ms" />
              </div>
            </div>
            <div className="rounded-lg border border-slate-100 bg-slate-50 p-3">
              <div className="text-[11px] text-slate-500">Samples</div>
              <div className="mt-1 text-base font-semibold">
                <MetricValue value={expLatency.end_to_end_ms.count} format="integer" />
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
