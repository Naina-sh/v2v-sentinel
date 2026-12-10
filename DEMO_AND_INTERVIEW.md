# V2V Sentinel — simple demo and interview guide

## The 30-second explanation

“V2V Sentinel investigates suspicious vehicle-network messages. The user selects an alert; Gemini decides which of three read-only tools to call. One tool reads telemetry, one runs my existing Random Forest with its original scaler and feature order, and one finds similar labelled events. The agent returns a Pydantic-validated risk assessment and streams an incident report. A human must approve before the report is saved. I used one custom bounded loop because one agent and three tools did not justify a larger orchestration framework.”

## What to show in the demo

1. Select `ALT-0001` and click **Investigate**.
2. Expand tool results in the execution timeline.
3. Explain that the attack score comes from the saved RF, not invented by Gemini.
4. Explain that the table contains similar dataset events, not previous messages from a made-up vehicle ID.
5. Show the risk card and report streaming.
6. Run another investigation and click **Stop**. Explain `AbortController` and backend async-generator cancellation.
7. Complete a run and approve it. Show the incident ID. Optionally reject another draft and explain that no file is written.
8. Open `backend/app/model.py` for the feature contract and `backend/app/agent.py` for the five-step loop.

## Questions you should be able to defend

### Why is this an agent rather than an LLM wrapper?

The LLM chooses functions and their arguments, receives their results, and must gather three kinds of evidence before assessment. The prediction and history come from real deterministic tools, not generated text. The workflow has state, validation, a step limit, streaming, traces, and a human-controlled action.

### Why not LangGraph?

There is one agent, no branching graph, and three tools. A custom async loop makes the control flow and five-step ceiling easy to inspect. LangGraph would be useful if I later add branching, durable checkpoints, or multiple agents; here it would mostly add dependencies and concepts.

### Why only one agent?

The same small evidence context is used for retrieval, risk, and reporting. Splitting it among agents would add model calls, handoff schemas, cost, and failure points without solving a separate responsibility at meaningful scale.

### How does the original model remain correct?

`VehicleIDS` loads the original scaler and RF. It reproduces sklearn's alphabetical `LabelEncoder` mappings, constructs a DataFrame in the original 11-column order, calls the saved scaler's `transform`, and then calls RF `predict_proba`. A startup check compares `scaler.feature_names_in_`, and tests compare the adapter with direct pipeline inference.

### Why not use the hybrid LSTM model?

The standalone RF satisfies the investigation use case with the same original tabular features and avoids TensorFlow memory/startup/deployment overhead. The hybrid artifacts remain available. This is a deliberate simplicity trade-off, not a claim that RF always performs better.

### Where is MCP used?

`backend/mcp_server.py` exposes `inspect_alert`, `classify_alert`, and `search_similar_events` through FastMCP stdio. The Gemini loop uses the same `ToolService` directly to avoid subprocess overhead. The MCP and Gemini paths therefore share validation and implementations. Be precise: the app exposes its tools through MCP; it does not claim that Gemini's internal loop uses an MCP transport.

### How does human approval work?

The completed investigation is held in server memory. The LLM has no save tool. React sends only an investigation ID and approved/rejected decision. Approval appends the server-held investigation to `reports.jsonl` and removes it from pending IDs; rejection only removes it. Replaying the same decision returns 404.

### How does streaming and Stop work?

FastAPI yields SSE events from an async generator. Tool events, structured assessment, report chunks, completion, and errors use the same stream. React parses chunks incrementally. Stop calls `AbortController.abort()`, closing the request and cancelling the async response generator. Since tools are read-only and saving occurs later, stopping has no incident-report side effect.

### What guardrails exist?

Strict alert IDs instead of arbitrary prompts, allow-listed tools, Pydantic argument/output schemas, a five-round limit, untrusted-data instructions, hidden current labels, report content checks, escaped Markdown rendering, exception redaction, and approval separation. These are basic demo guardrails, not complete automotive security.

### What is logged?

`traces.jsonl` contains trace ID, status, total latency, token totals, and timestamped LLM/tool events with per-call latency. The UI exposes trace ID, total latency, and tokens. No API key is logged.

### What would you improve with more time?

First, durable storage and authentication. Second, a real timestamped V2V event stream. Third, evaluate risk/report quality against analyst-labelled scenarios and calibrate the RF score. I would add infrastructure only after those needs, not add more agents just for feature count.

### What happens if Gemini fails?

The stream emits an error and React shows Retry. Invalid structured output is rejected. Tool errors are returned to the model for possible recovery within the step limit. Missing required evidence never becomes a fabricated final assessment.

## Code walkthrough suggestion

Use `backend/app/agent.py` as the interesting code:

- `max_steps=5` makes execution bounded.
- `required` defines the evidence contract.
- `self.tools.execute(...)` is the only tool dispatch path.
- `response_schema=Assessment` plus `Assessment.model_validate(...)` protects the UI.
- `generate_content_stream` produces real report chunks.
- The `complete` event is emitted before any approval, not after saving.

Then show `backend/app/main.py::decide_report` to explain the human write boundary.

## Honest statements to keep straight

- Say **“attack score”**, not “probability that is definitely correct.”
- Say **“similar labelled dataset events”**, not “this vehicle's past alerts.”
- Say **“approved reports are saved locally”**, not “stored permanently on Render Free.”
- Say **“no-key tests use a fake Gemini client”**, not “tests prove the live Gemini integration.”
- Say **“recommendations only”**, not “the agent isolates real vehicles.”
