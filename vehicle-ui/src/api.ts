import type { AgentEvent, Alert } from "./types";

const API_BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

async function errorMessage(response: Response): Promise<string> {
  try {
    const body = await response.json();
    return body.detail ?? `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function fetchAlerts(): Promise<Alert[]> {
  const response = await fetch(`${API_BASE}/api/alerts`);
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export async function fetchHealth(): Promise<{ status: string; model_ready: boolean; gemini_configured: boolean }> {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export async function streamInvestigation(
  alertId: string,
  signal: AbortSignal,
  onEvent: (event: AgentEvent) => void,
): Promise<void> {
  const response = await fetch(`${API_BASE}/api/investigations/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alert_id: alertId }),
    signal,
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  if (!response.body) throw new Error("This browser does not support streaming responses.");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const consume = (block: string) => {
    const data = block
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trim())
      .join("\n");
    if (data) onEvent(JSON.parse(data) as AgentEvent);
  };

  while (true) {
    const { done, value } = await reader.read();
    buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    blocks.forEach(consume);
    if (done) {
      if (buffer.trim()) consume(buffer);
      break;
    }
  }
}

export async function submitReportDecision(investigationId: string, decision: "approved" | "rejected") {
  const response = await fetch(`${API_BASE}/api/reports/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ investigation_id: investigationId, decision }),
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json() as Promise<{ status: string; incident_id?: string; message?: string }>;
}
