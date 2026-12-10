export interface Alert {
  alert_id: string;
  event_ref: string;
  vehicle_type: "Ambulance" | "Bike" | "Car" | "Truck";
  priority: number;
  pos_x: number;
  pos_y: number;
  weather: "Clear" | "Fog" | "Rain";
  speed: number;
  brake: number;
  acc: number;
  delay: number;
  msg_rate: number;
  duplicate: number;
  queue_reason: string;
}

export interface Prediction {
  alert_id: string;
  prediction: "ATTACK" | "NORMAL";
  attack_score: number;
  model: string;
  preprocessing: string;
  indicators: string[];
  note: string;
}

export interface HistoricalEvent {
  event_ref: string;
  distance: number;
  historical_label: "ATTACK" | "NORMAL";
  vehicle_type: string;
  weather: string;
  speed: number;
  delay: number;
  msg_rate: number;
  duplicate: number;
}

export interface HistoryResult {
  alert_id: string;
  events: HistoricalEvent[];
  historical_attack_rate: number | null;
  filters: { same_vehicle_type: boolean; same_weather: boolean };
  note: string;
}

export interface Assessment {
  alert_id: string;
  risk_level: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  attack_likely: boolean;
  confidence: number;
  summary: string;
  key_findings: string[];
  recommended_actions: string[];
}

export interface Evidence {
  inspect_alert?: Alert;
  classify_alert?: Prediction;
  search_similar_events?: HistoryResult;
}

export interface Investigation {
  investigation_id: string;
  alert_id: string;
  status: "awaiting_approval";
  assessment: Assessment;
  evidence: Evidence;
  report_markdown: string;
  trace_id: string;
  total_latency_ms: number;
  token_usage: { prompt: number; candidates: number; total: number };
  created_at: string;
}

export type AgentEvent =
  | { type: "status"; message: string; trace_id?: string }
  | { type: "tool_call"; name: string; arguments: Record<string, unknown>; step: number }
  | { type: "tool_result"; name: string; result: Record<string, unknown>; latency_ms: number; step: number }
  | { type: "assessment"; assessment: Assessment }
  | { type: "report_chunk"; text: string }
  | { type: "complete"; investigation: Investigation }
  | { type: "error"; message: string; trace_id?: string };

export type RunState = "idle" | "running" | "awaiting_approval" | "stopped" | "error" | "saved" | "rejected";
