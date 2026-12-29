import type {
  ColdStartFilter,
  DashboardSummary,
  ExperimentComparison,
  ExperimentListResponse,
  PaperListResponse,
  QueryRequest,
  QueryResponse,
  StreamErrorPayload,
  TelemetrySummary
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail.trim()) {
      return body.detail;
    }
  } catch {
    return response.statusText || `HTTP ${response.status}`;
  }
  return response.statusText || `HTTP ${response.status}`;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      Accept: "application/json",
      ...(init?.headers ?? {})
    }
  });
  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(response.status, detail);
  }
  return (await response.json()) as T;
}

export async function fetchDashboardSummary(
  windowHours: number,
  signal?: AbortSignal
): Promise<DashboardSummary> {
  return fetchJson<DashboardSummary>(
    `/api/v1/dashboard/summary?window_hours=${encodeURIComponent(String(windowHours))}`,
    { signal }
  );
}

export async function fetchTelemetrySummary(
  windowHours: number,
  coldStart: ColdStartFilter,
  signal?: AbortSignal
): Promise<TelemetrySummary> {
  const params = new URLSearchParams({ window_hours: String(windowHours) });
  if (coldStart !== "all") {
    params.set("cold_start", coldStart);
  }
  return fetchJson<TelemetrySummary>(`/api/v1/telemetry/summary?${params.toString()}`, {
    signal
  });
}

export async function fetchExperiments(signal?: AbortSignal): Promise<ExperimentListResponse> {
  return fetchJson<ExperimentListResponse>("/api/v1/experiments?page=1&page_size=100", {
    signal
  });
}

export async function fetchExperimentComparison(
  idA: string,
  idB: string,
  signal?: AbortSignal
): Promise<ExperimentComparison> {
  const params = new URLSearchParams({ a: idA, b: idB });
  return fetchJson<ExperimentComparison>(`/api/v1/experiments/compare?${params.toString()}`, {
    signal
  });
}

export async function fetchPapers(pageSize = 20, signal?: AbortSignal): Promise<PaperListResponse> {
  return fetchJson<PaperListResponse>(`/api/v1/papers/?page=1&page_size=${pageSize}`, {
    signal
  });
}

export async function postQuery(
  payload: QueryRequest,
  signal?: AbortSignal
): Promise<QueryResponse> {
  return fetchJson<QueryResponse>("/api/v1/query/", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, stream: false }),
    signal
  });
}

interface ParsedSseEvent {
  event: string;
  data: string;
}

function parseSseBlock(block: string): ParsedSseEvent | null {
  const lines = block.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  return { event: eventName, data: dataLines.join("\n") };
}

export async function streamQuery(
  payload: QueryRequest,
  handlers: {
    onToken: (delta: string) => void;
    onDone: (result: QueryResponse) => void;
    signal?: AbortSignal;
  }
): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/api/v1/query/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream"
      },
      body: JSON.stringify({ ...payload, stream: true }),
      signal: handlers.signal
    });
  } catch (err) {
    if (handlers.signal?.aborted) {
      throw err;
    }
    const fallback = await postQuery(payload, handlers.signal);
    handlers.onDone(fallback);
    return;
  }

  if (response.status === 404 || response.status === 405 || response.status === 501) {
    const fallback = await postQuery(payload, handlers.signal);
    handlers.onDone(fallback);
    return;
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response);
    throw new ApiError(response.status, detail);
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (!response.body || !contentType.includes("text/event-stream")) {
    const fallback = await postQuery(payload, handlers.signal);
    handlers.onDone(fallback);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      const parsed = parseSseBlock(part);
      if (!parsed) {
        continue;
      }
      if (parsed.event === "token") {
        const tokenPayload = JSON.parse(parsed.data) as { delta?: string };
        if (typeof tokenPayload.delta === "string") {
          handlers.onToken(tokenPayload.delta);
        }
      } else if (parsed.event === "done") {
        receivedDone = true;
        const result = JSON.parse(parsed.data) as QueryResponse;
        handlers.onDone(result);
      } else if (parsed.event === "error") {
        const errPayload = JSON.parse(parsed.data) as StreamErrorPayload;
        throw new ApiError(
          errPayload.status_code || 502,
          errPayload.detail || errPayload.error_type || "Streaming error"
        );
      }
    }
  }

  const trailing = buffer.trim();
  if (!receivedDone && trailing) {
    const parsed = parseSseBlock(trailing);
    if (parsed?.event === "done") {
      receivedDone = true;
      handlers.onDone(JSON.parse(parsed.data) as QueryResponse);
    } else if (parsed?.event === "error") {
      const errPayload = JSON.parse(parsed.data) as StreamErrorPayload;
      throw new ApiError(
        errPayload.status_code || 502,
        errPayload.detail || errPayload.error_type || "Streaming error"
      );
    }
  }

  if (!receivedDone) {
    const fallback = await postQuery(payload, handlers.signal);
    handlers.onDone(fallback);
  }
}
