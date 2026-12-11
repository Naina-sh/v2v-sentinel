import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { fetchAlerts, fetchHealth, streamInvestigation, submitReportDecision } from "./api";
import type {
  AgentEvent,
  Alert,
  Assessment,
  Evidence,
  HistoryResult,
  Investigation,
  Prediction,
  RunState,
} from "./types";
import VehicleNetwork from "./VehicleNetwork";
import "./App.css";

type TimelineEvent = Extract<AgentEvent, { type: "status" | "tool_call" | "tool_result" }>;

const toolLabels: Record<string, string> = {
  inspect_alert: "Inspect alert telemetry",
  classify_alert: "Run original IDS model",
  search_similar_events: "Search similar history",
};

function App() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [health, setHealth] = useState<{ model_ready: boolean; gemini_configured: boolean } | null>(null);
  const [loadError, setLoadError] = useState("");
  const [runState, setRunState] = useState<RunState>("idle");
  const [status, setStatus] = useState("Select an alert to begin");
  const [timeline, setTimeline] = useState<TimelineEvent[]>([]);
  const [evidence, setEvidence] = useState<Evidence>({});
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [report, setReport] = useState("");
  const [investigation, setInvestigation] = useState<Investigation | null>(null);
  const [error, setError] = useState("");
  const [decisionPending, setDecisionPending] = useState(false);
  const [incidentId, setIncidentId] = useState("");
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    let active = true;
    Promise.all([fetchAlerts(), fetchHealth()])
      .then(([alertData, healthData]) => {
        if (!active) return;
        setAlerts(alertData);
        setSelectedId(alertData[0]?.alert_id ?? "");
        setHealth(healthData);
      })
      .catch((reason: Error) => {
        if (active) setLoadError(reason.message);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => () => abortRef.current?.abort(), []);

  const selected = alerts.find((alert) => alert.alert_id === selectedId);
  const running = runState === "running";
  const prediction = evidence.classify_alert;
  const history = evidence.search_similar_events;

  function clearInvestigation() {
    setTimeline([]);
    setEvidence({});
    setAssessment(null);
    setReport("");
    setInvestigation(null);
    setError("");
    setIncidentId("");
    setRunState("idle");
    setStatus("Select an alert to begin");
  }

  function chooseAlert(alertId: string) {
    if (running) return;
    setSelectedId(alertId);
    clearInvestigation();
  }

  function handleAgentEvent(event: AgentEvent) {
    switch (event.type) {
      case "status":
        setStatus(event.message);
        setTimeline((items) => [...items, event]);
        break;
      case "tool_call":
        setStatus(`${toolLabels[event.name] ?? event.name}…`);
        setTimeline((items) => [...items, event]);
        break;
      case "tool_result":
        setTimeline((items) => [...items, event]);
        if (event.result.error) break;
        if (event.name === "inspect_alert") {
          setEvidence((current) => ({ ...current, inspect_alert: event.result as unknown as Alert }));
        } else if (event.name === "classify_alert") {
          setEvidence((current) => ({ ...current, classify_alert: event.result as unknown as Prediction }));
        } else if (event.name === "search_similar_events") {
          setEvidence((current) => ({ ...current, search_similar_events: event.result as unknown as HistoryResult }));
        }
        break;
      case "assessment":
        setAssessment(event.assessment);
        break;
      case "report_chunk":
        setReport((current) => current + event.text);
        break;
      case "complete":
        setInvestigation(event.investigation);
        setAssessment(event.investigation.assessment);
        setEvidence(event.investigation.evidence);
        setReport(event.investigation.report_markdown);
        setRunState("awaiting_approval");
        setStatus("Investigation complete · approval required");
        break;
      case "error":
        setError(event.message);
        setRunState("error");
        setStatus("Investigation failed");
        break;
    }
  }

  async function startInvestigation() {
    if (!selectedId || running) return;
    clearInvestigation();
    setRunState("running");
    setStatus("Connecting to the investigation agent…");
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      let terminalEventReceived = false;
      await streamInvestigation(selectedId, controller.signal, (event) => {
        if (event.type === "complete" || event.type === "error") terminalEventReceived = true;
        handleAgentEvent(event);
      });
      if (!terminalEventReceived) {
        throw new Error("The investigation stream ended before completion. Please retry.");
      }
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === "AbortError") {
        setRunState("stopped");
        setStatus("Investigation stopped · no report was saved");
      } else {
        setError(reason instanceof Error ? reason.message : "The investigation could not be completed.");
        setRunState("error");
        setStatus("Investigation failed");
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }

  async function decide(decision: "approved" | "rejected") {
    if (!investigation) return;
    setDecisionPending(true);
    setError("");
    try {
      const result = await submitReportDecision(investigation.investigation_id, decision);
      if (decision === "approved") {
        setIncidentId(result.incident_id ?? "");
        setRunState("saved");
        setStatus("Incident report approved and saved");
      } else {
        setRunState("rejected");
        setStatus("Draft rejected · no report was saved");
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not record your decision.");
    } finally {
      setDecisionPending(false);
    }
  }

  function downloadReport() {
    if (!investigation || !incidentId) return;
    const content = `# ${incidentId}\n\nAlert: ${investigation.alert_id}\n\n${investigation.report_markdown}`;
    const url = URL.createObjectURL(new Blob([content], { type: "text/markdown" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = `${incidentId}.md`;
    link.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">S</div>
          <div>
            <div className="brand-name">V2V <span>SENTINEL</span></div>
            <div className="brand-subtitle">Vehicle cybersecurity investigation</div>
          </div>
        </div>
        <div className="system-status">
          <span className={`status-dot ${health?.model_ready ? "online" : ""}`} />
          {health ? "IDS model ready" : "Connecting…"}
          <span className="status-divider" />
          <span className="mono">LOCAL RF + GEMINI</span>
        </div>
      </header>

      {loadError && <div className="global-banner error-banner">Could not load Sentinel: {loadError}. Start FastAPI and refresh.</div>}
      {health && !health.gemini_configured && (
        <div className="global-banner warning-banner">Gemini is not configured. Add <code>GEMINI_API_KEY</code> to <code>.env</code> and restart FastAPI.</div>
      )}

      <main className="app-layout">
        <aside className="alert-sidebar">
          <div className="sidebar-heading">
            <div>
              <span className="eyebrow">INCOMING QUEUE</span>
              <h2>Recorded alerts</h2>
            </div>
            <span className="count-badge">{alerts.length}</span>
          </div>
          <p className="sidebar-note">A fixed sample from your V2V dataset. Current labels stay hidden during investigation.</p>

          <div className="alert-list">
            {alerts.map((alert) => (
              <button
                className={`alert-item ${selectedId === alert.alert_id ? "selected" : ""}`}
                key={alert.alert_id}
                onClick={() => chooseAlert(alert.alert_id)}
                disabled={running}
              >
                <div className="alert-item-top">
                  <span className="mono alert-id">{alert.alert_id}</span>
                  <span className="vehicle-tag">{alert.vehicle_type}</span>
                </div>
                <div className="alert-reason">{alert.queue_reason}</div>
                <div className="alert-metrics mono">
                  <span>{alert.speed.toFixed(0)} <small>km/h</small></span>
                  <span>{alert.delay.toFixed(2)} <small>s delay</small></span>
                  <span>×{alert.duplicate} <small>dup</small></span>
                </div>
              </button>
            ))}
          </div>

          <button
            className="primary-button investigate-button"
            onClick={startInvestigation}
            disabled={!selectedId || running || !health?.gemini_configured}
          >
            <span aria-hidden="true">✦</span>
            {running ? "Investigation in progress" : `Investigate ${selectedId || "alert"}`}
          </button>
          <div className="sidebar-footnote">Read-only tools. Human-controlled report filing.</div>
        </aside>

        <section className="workspace">
          <div className="workspace-header">
            <div>
              <span className="eyebrow">ACTIVE INVESTIGATION</span>
              <h1>{selectedId || "No alert selected"}</h1>
              {selected && (
                <div className="selected-context">
                  <span>{selected.vehicle_type}</span><i />
                  <span>{selected.weather} weather</span><i />
                  <span className="mono">{selected.event_ref}</span>
                </div>
              )}
            </div>
            <div className="run-controls">
              <span className={`run-state ${runState}`}><span />{runState.replaceAll("_", " ")}</span>
              {running && <button className="stop-button" onClick={() => abortRef.current?.abort()}>■ Stop</button>}
            </div>
          </div>

          <div className="status-line" aria-live="polite">
            {running && <span className="spinner" />}
            <span>{status}</span>
          </div>

          <VehicleNetwork alerts={alerts} selectedAlertId={selectedId} />

          {runState === "idle" && timeline.length === 0 ? (
            <div className="empty-state">
              <div className="empty-radar"><span>✦</span></div>
              <span className="eyebrow">READY FOR INVESTIGATION</span>
              <h2>Evidence before conclusions.</h2>
              <p>Gemini plans the workflow and chooses tools. Your trained IDS supplies the prediction; labelled nearest neighbours add historical context.</p>
              <div className="workflow-steps">
                <div><b>01</b><span>Inspect<br /><small>Alert telemetry</small></span></div>
                <div><b>02</b><span>Investigate<br /><small>ML + history tools</small></span></div>
                <div><b>03</b><span>Review<br /><small>Approve or reject</small></span></div>
              </div>
            </div>
          ) : (
            <div className="investigation-grid">
              <section className="card timeline-card">
                <div className="card-heading">
                  <div><span className="eyebrow">AGENT TRANSPARENCY</span><h2>Execution timeline</h2></div>
                  <span className="step-limit mono">MAX 5 STEPS</span>
                </div>
                <div className="timeline">
                  {timeline.map((event, index) => (
                    <div className={`timeline-event ${event.type}`} key={`${index}-${event.type}`}>
                      <div className="timeline-marker">{event.type === "tool_result" ? "✓" : event.type === "tool_call" ? "↗" : "·"}</div>
                      <div className="timeline-content">
                        {event.type === "status" && <p>{event.message}</p>}
                        {event.type === "tool_call" && (
                          <>
                            <p><strong>{toolLabels[event.name] ?? event.name}</strong><span className="mono step-label">STEP {event.step}</span></p>
                            <code className="tool-call">{event.name}({JSON.stringify(event.arguments)})</code>
                          </>
                        )}
                        {event.type === "tool_result" && (
                          <>
                            <p><strong>{toolLabels[event.name] ?? event.name}</strong><span className="mono latency">{event.latency_ms} ms</span></p>
                            <details>
                              <summary>View tool result</summary>
                              <pre>{JSON.stringify(event.result, null, 2)}</pre>
                            </details>
                          </>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </section>

              <div className="findings-column">
                {prediction && (
                  <section className="card prediction-card">
                    <div className="card-heading compact"><span className="eyebrow">ORIGINAL ML PIPELINE</span><span className={`prediction-label ${prediction.prediction.toLowerCase()}`}>{prediction.prediction}</span></div>
                    <div className="score-row"><strong>{(prediction.attack_score * 100).toFixed(1)}%</strong><span>Random Forest<br />attack score</span></div>
                    <div className="score-track"><span style={{ width: `${prediction.attack_score * 100}%` }} /></div>
                    <ul className="indicator-list">{prediction.indicators.map((item) => <li key={item}>{item}</li>)}</ul>
                    <p className="card-note">Saved scaler + original 11-feature order. Score is not calibrated certainty.</p>
                  </section>
                )}

                {history && (
                  <section className="card history-card">
                    <div className="card-heading compact">
                      <div><span className="eyebrow">LABELLED DATASET NEIGHBOURS</span><h3>Similar historical events</h3></div>
                      {history.historical_attack_rate !== null && <strong className="history-rate">{(history.historical_attack_rate * 100).toFixed(0)}% attack</strong>}
                    </div>
                    <div className="table-wrap">
                      <table>
                        <thead><tr><th>Event</th><th>Label</th><th>Speed</th><th>Delay</th><th>Distance</th></tr></thead>
                        <tbody>{history.events.map((event) => (
                          <tr key={event.event_ref}><td className="mono">{event.event_ref}</td><td><span className={`table-label ${event.historical_label.toLowerCase()}`}>{event.historical_label}</span></td><td>{event.speed.toFixed(0)} km/h</td><td>{event.delay.toFixed(2)} s</td><td className="mono">{event.distance.toFixed(2)}</td></tr>
                        ))}</tbody>
                      </table>
                    </div>
                    <p className="card-note">Nearest neighbours—not a vehicle-specific timeline.</p>
                  </section>
                )}
              </div>
            </div>
          )}

          {assessment && (
            <section className={`card assessment-card risk-${assessment.risk_level.toLowerCase()}`}>
              <div className="risk-summary">
                <div><span className="eyebrow">VALIDATED AI ASSESSMENT</span><h2>{assessment.risk_level} RISK</h2><p>{assessment.summary}</p></div>
                <div className="confidence"><strong>{(assessment.confidence * 100).toFixed(0)}%</strong><span>assessment<br />confidence</span></div>
              </div>
              <div className="assessment-columns">
                <div><h3>Key findings</h3><ul>{assessment.key_findings.map((finding) => <li key={finding}>{finding}</li>)}</ul></div>
                <div><h3>Proposed response</h3><ul>{assessment.recommended_actions.map((action) => <li key={action}>{action}</li>)}</ul></div>
              </div>
            </section>
          )}

          {report && (
            <section className="card report-card">
              <div className="card-heading">
                <div><span className="eyebrow">GENERATED INCIDENT REPORT</span><h2>Analyst handover</h2></div>
                {running && <span className="streaming-badge"><span /> STREAMING</span>}
              </div>
              <article className="markdown-report"><ReactMarkdown>{report}</ReactMarkdown></article>
            </section>
          )}

          {error && <div className="action-message error-banner" role="alert"><div><strong>Needs attention</strong><p>{error}</p></div>{runState === "error" && <button onClick={startInvestigation}>Retry investigation</button>}</div>}
          {runState === "stopped" && <div className="action-message"><div><strong>Investigation stopped</strong><p>No report was approved or saved. You can safely restart.</p></div><button onClick={startInvestigation}>Start again</button></div>}

          {investigation && runState === "awaiting_approval" && (
            <section className="approval-card">
              <div><span className="eyebrow">HUMAN-IN-THE-LOOP</span><h2>Review before filing</h2><p>Approving writes this investigation to the incident JSONL audit log. Rejecting discards the pending draft.</p></div>
              <div className="approval-actions">
                <button className="reject-button" disabled={decisionPending} onClick={() => decide("rejected")}>Reject draft</button>
                <button className="primary-button" disabled={decisionPending} onClick={() => decide("approved")}>{decisionPending ? "Recording…" : "✓ Approve & save report"}</button>
              </div>
            </section>
          )}

          {runState === "saved" && <div className="action-message success-banner"><div><strong>Report saved · <span className="mono">{incidentId}</span></strong><p>Human approval recorded in <code>backend/data/reports.jsonl</code>.</p></div><button onClick={downloadReport}>Download report</button></div>}
          {runState === "rejected" && <div className="action-message"><div><strong>Draft rejected</strong><p>The draft was removed from the pending queue and was not saved.</p></div><button onClick={startInvestigation}>Investigate again</button></div>}

          {investigation && (
            <div className="trace-footer mono">
              TRACE {investigation.trace_id}<span>·</span>{(investigation.total_latency_ms / 1000).toFixed(1)} s<span>·</span>{investigation.token_usage.total} TOKENS
            </div>
          )}
        </section>
      </main>
      <footer className="app-footer">V2V Sentinel uses historical simulation data for demonstration. Recommendations do not control real vehicles.</footer>
    </div>
  );
}

export default App;
