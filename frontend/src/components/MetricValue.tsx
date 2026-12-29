import { isFiniteNumber } from "../utils/format";

export type MetricFormat =
  | "number"
  | "percent"
  | "currency"
  | "ms"
  | "integer"
  | "delta"
  | "relative_delta"
  | "ratio";

export type DeltaPolarity = "higher" | "lower" | "neutral";

interface MetricValueProps {
  value: number | null | undefined;
  format?: MetricFormat;
  decimals?: number;
  className?: string;
  polarity?: DeltaPolarity;
  currencyPrefix?: boolean;
  msSuffix?: boolean;
}

export function formatMetricText(
  value: number,
  format: MetricFormat,
  decimals?: number,
  options?: { currencyPrefix?: boolean; msSuffix?: boolean }
): string {
  const safeVal = Math.abs(value) < 1e-12 ? 0 : value;
  switch (format) {
    case "percent": {
      const places = decimals ?? 1;
      return `${(safeVal * 100).toFixed(places)}%`;
    }
    case "currency": {
      const places = decimals ?? 4;
      const absFormatted = Math.abs(safeVal).toFixed(places);
      const prefix = options?.currencyPrefix === false ? "" : "$";
      return safeVal < 0 ? `-${prefix}${absFormatted}` : `${prefix}${absFormatted}`;
    }
    case "ms": {
      const places = decimals ?? 1;
      const suffix = options?.msSuffix === false ? "" : " ms";
      return `${safeVal.toFixed(places)}${suffix}`;
    }
    case "integer":
      return Math.round(safeVal).toLocaleString("en-US");
    case "delta": {
      const places = decimals ?? 3;
      const sign = safeVal > 0 ? "+" : "";
      if (options?.currencyPrefix) {
        const absFormatted = Math.abs(safeVal).toFixed(places);
        if (safeVal < 0) {
          return `-$${absFormatted}`;
        }
        return `${sign}$${absFormatted}`;
      }
      const suffix = options?.msSuffix ? " ms" : "";
      return `${sign}${safeVal.toFixed(places)}${suffix}`;
    }
    case "relative_delta": {
      const places = decimals ?? 1;
      const pct = safeVal * 100;
      const sign = pct > 0 ? "+" : "";
      return `${sign}${pct.toFixed(places)}%`;
    }
    case "ratio":
    case "number":
    default: {
      const places = decimals ?? 3;
      return safeVal.toFixed(places);
    }
  }
}

function getPolarityClass(
  value: number,
  format: MetricFormat,
  polarity: DeltaPolarity | undefined
): string {
  if (!polarity || polarity === "neutral" || (format !== "delta" && format !== "relative_delta")) {
    return "";
  }
  if (Math.abs(value) < 1e-12) {
    return "inline-flex items-center rounded-md border border-slate-200 bg-slate-50 px-1.5 py-0.5 text-slate-600";
  }
  const favorable = polarity === "higher" ? value > 0 : value < 0;
  return favorable
    ? "inline-flex items-center rounded-md border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-700"
    : "inline-flex items-center rounded-md border border-rose-200 bg-rose-50 px-1.5 py-0.5 text-rose-700";
}

export function MetricValue({
  value,
  format = "number",
  decimals,
  className = "",
  polarity,
  currencyPrefix,
  msSuffix
}: MetricValueProps) {
  if (!isFiniteNumber(value)) {
    return (
      <span
        title="Not measured"
        aria-label="Not measured"
        className={`inline-flex items-center rounded-md border border-slate-200 bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-500 ${className}`.trim()}
      >
        N/A
      </span>
    );
  }

  const formatted = formatMetricText(value, format, decimals, { currencyPrefix, msSuffix });
  const toneClass = getPolarityClass(value, format, polarity);

  return (
    <span className={`font-mono tabular-nums ${toneClass} ${className}`.trim()}>
      {formatted}
    </span>
  );
}
