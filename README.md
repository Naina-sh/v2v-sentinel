# V2V Sentinel 🚗🛡️

**An AI-powered vehicle cybersecurity investigation agent**, built around the existing V2V dataset and trained Intrusion Detection System (IDS).

V2V Sentinel is not a chatbot. An analyst selects a recorded vehicle-network alert. Gemini plans a bounded investigation, chooses tools, retrieves alert telemetry, runs the original ML pipeline, compares similar labelled events, and produces a validated risk assessment and streaming incident report. **Nothing is saved until a human approves it.**

> **Submission links — final links**
>
> - Public repository: https://github.com/Naina-sh/v2v-sentinel
> - Live deployment: https://v2v-sentinel.onrender.com
> - Demo video with face cam: https://drive.google.com/file/d/1Jk4Oc-cbi90oFp70YSQ7G6LuqaTCVhyY/view?usp=drive_link
>
> Add the demo video link before submission. GitHub and the live deployment are already verified.

---

## 1. The problem

V2V networks carry safety-critical messages such as speed, braking, position, and communication delay. An IDS can flag a suspicious packet, but an analyst still needs to answer:

1. What exactly is suspicious about this alert?
2. What does the trained IDS predict, and how strong is its score?
3. Do similar labelled events support or contradict that prediction?
4. What is the risk, and what should a human do next?

Doing this manually across raw telemetry, model outputs, and historical data is slow and difficult to audit. V2V Sentinel automates the **read-only investigation**, while keeping report filing under human control.

## 2. Core workflow

```text
React + TypeScript
       │ select ALT-0001
       │ POST /api/investigations/stream (SSE)
       ▼
FastAPI custom agent loop ─────────────── maximum 5 tool-planning rounds
       │
       │ Gemini decides which functions to call
       ├─► inspect_alert          → current telemetry, current label hidden
       ├─► classify_alert         → original StandardScaler + Random Forest
       └─► search_similar_events  → nearest labelled events in scaled feature space
       │
       ├─► Pydantic-validated risk assessment
       ├─► Gemini report stream → React displays chunks immediately
       ▼
Human review: Approve & save / Reject
       │
       └─► approved reports only → backend/data/reports.jsonl
```

The LLM has **no report-saving tool**. Saving is a separate FastAPI operation that requires a server-held, completed investigation ID and an explicit human decision.

## 3. What is implemented

### Backend

- **Gemini tool calling:** three allow-listed functions with validated arguments.
- **Bounded custom orchestration:** five tool-planning rounds, plus structured assessment and report generation. Missing evidence causes a retryable failure instead of a hallucinated conclusion.
- **MCP:** `backend/mcp_server.py` exposes the same three tools over MCP stdio.
- **Structured outputs:** Gemini's assessment is constrained and validated with the Pydantic `Assessment` schema.
- **Observability:** every investigation writes a JSONL trace with LLM phases, tool arguments/results, latency, token usage, final status, and trace ID.
- **Guardrails:** strict alert IDs, no arbitrary user prompt, allow-listed tools, Pydantic input/output validation, a system-level untrusted-data instruction, report content checks, and graceful SSE errors.
- **Human approval:** rejected drafts are not written; approved drafts are appended to an audit JSONL file exactly once.

### Frontend

- React 19 + TypeScript + Vite.
- Real **Server-Sent Events (SSE)** consumption using `fetch` and a stream reader.
- **Stop button** using `AbortController`; aborted investigations never reach the approval queue.
- Execution timeline with actual tool names, arguments, results, and latencies.
- ML score card, historical-event table, validated risk card, and streaming report.
- Loading, error/retry, stopped, rejected, approved, and report-download states.
- Responsive layout and no raw HTML rendering in Markdown.

---

## 4. Original ML model: exact reuse

The application uses these existing artifacts without retraining:

- `vehicle_rf_smote_model_v2.pkl`
- `vehicle_scaler_v2.pkl`
- `final_merged_v2v_fixed.csv`

The original training script is `vehicle_model_smote_v2.py`.

### Preserved preprocessing

1. Strip `vehicle_type` and `weather` strings.
2. Reproduce the original `LabelEncoder` mappings:
   - `Ambulance=0, Bike=1, Car=2, Truck=3`
   - `Clear=0, Fog=1, Rain=2`
3. Build a DataFrame in this **exact order**:

```python
[
    "vehicle_type", "priority", "pos_x", "pos_y", "weather",
    "speed", "brake", "acc", "delay", "msg_rate", "duplicate",
]
```

4. Call `vehicle_scaler_v2.pkl.transform(...)`; never fit a new scaler.
5. Call the saved Random Forest's `predict` and `predict_proba` on those 11 scaled features.

`backend/app/model.py` verifies the saved scaler's `feature_names_in_` at startup. `backend/tests/test_model_and_tools.py` verifies the feature order, category mappings, and prediction against the direct original pipeline.

### Why the standalone RF instead of the hybrid LSTM + RF?

| Decision | Benefit | Trade-off |
|---|---|---|
| Standalone RF + scaler | Same original 11-feature contract; much smaller/faster web service; no TensorFlow runtime; easier to explain and deploy | Does not use the 16 learned LSTM features |
| Hybrid LSTM + RF (not used by Sentinel) | Uses the project's other trained approach | Adds TensorFlow, memory, startup latency, and deployment complexity for this assignment |

The hybrid artifacts and training code remain untouched. This is an intentional deployment trade-off, not a claim that one model is universally better.

### Honest historical context

The dataset has **no vehicle IDs or timestamps**. Therefore, `search_similar_events` does not pretend to find “previous messages from this vehicle.” It returns nearest labelled dataset rows using Euclidean distance in the saved scaler's 11-feature space, filtered by vehicle type and optionally weather. The current row and its ground-truth label are excluded from the investigation evidence.

The RF attack score is a vote probability, **not calibrated certainty**.

---

## 5. Tools and API

### Agent tools

| Tool | Validated input | Output |
|---|---|---|
| `inspect_alert` | `alert_id` | Current alert telemetry; hidden current label is not returned |
| `classify_alert` | `alert_id` | ATTACK/NORMAL, attack score, model metadata, domain indicators |
| `search_similar_events` | `alert_id`, `limit` 1–8, `same_weather` | Up to eight nearest labelled events, distances, historical attack rate |

### HTTP endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Model and Gemini readiness; never returns secrets |
| GET | `/api/alerts` | Eight deterministic demo alerts |
| POST | `/api/investigations/stream` | Start an SSE investigation; body: `{"alert_id":"ALT-0001"}` |
| POST | `/api/reports/decision` | Approve or reject a server-held pending investigation |
| GET | `/docs` | FastAPI interactive API documentation in development |

### Main source files

```text
backend/
├── app/
│   ├── agent.py          # bounded Gemini loop, structured output, report stream
│   ├── model.py          # original RF/scaler adapter and feature contract
│   ├── repository.py     # stable alert queue + nearest historical events
│   ├── tools.py          # shared tool implementations and declarations
│   ├── schemas.py        # Pydantic API and Gemini-output schemas
│   ├── guardrails.py     # report output checks
│   ├── observability.py  # JSONL LLM/tool/token/latency traces
│   └── main.py           # FastAPI, SSE, approvals, static React hosting
├── tests/                # no-key tests, including a fake Gemini client
└── mcp_server.py         # MCP stdio adapter for the same tools
vehicle-ui/
├── src/App.tsx           # alert console, timeline, approval and Stop UX
├── src/api.ts            # fetch + incremental SSE parser
├── src/types.ts          # shared frontend event/evidence types
└── src/App.css           # responsive interface
```

---

## 6. Local setup

### Prerequisites

- Python 3.12 (the saved artifacts were tested with 3.12.1)
- Node.js 20+ and npm
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)
- The included dataset and `.pkl` model files; no training is required

### 1. Install backend dependencies

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r backend/requirements-dev.txt
```

### 2. Configure secrets

Windows:

```powershell
Copy-Item .env.example .env
```

macOS/Linux:

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
FRONTEND_URL=http://localhost:5173
```

`.env` is gitignored. Never put the real key in React, `VITE_*` variables, source code, screenshots, GitHub, or the demo video.

### 3. Install frontend dependencies

```bash
cd vehicle-ui
npm ci
cd ..
```

### 4. Run in development mode

Terminal 1:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2:

```bash
cd vehicle-ui
npm run dev
```

Open **http://localhost:5173**. Vite proxies `/api` to FastAPI.

### 5. Run the production build locally

```bash
cd vehicle-ui
npm run build
cd ..
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**. FastAPI serves `vehicle-ui/dist` and the API from one service.


---

## 8. Technical decisions and alternatives

| Area | Chosen approach | Alternative considered | Reason |
|---|---|---|---|
| Orchestration | Small custom async loop | LangGraph / another agent framework | The workflow has one agent and three tools. A graph framework would add concepts without improving this focused flow. The loop is explicit, bounded, and easy to debug. |
| Agent count | One investigator | Separate retrieval/risk/report agents | All steps share one small context. Multiple agents would add cost and handoff failure modes with no clear benefit. |
| Structured output | Pydantic `Assessment` | Parse free-form Markdown headings | Schemas reject missing/wrong fields before React consumes them. |
| Streaming | SSE over a POST fetch stream | WebSockets | SSE is one-way, which matches this workflow; it needs less protocol and connection management. POST keeps the request body conventional. |
| Stop | `AbortController` + async generator cancellation | Background job queue | No long-running side effects exist before approval, so a queue would be unnecessary. |
| Frontend/backend deployment | One FastAPI service serving built React | Separate Vercel + Render services | One URL, no production CORS configuration, one deployment to verify. |
| Observability | Local structured JSONL traces | Langfuse/LangSmith | No extra account or external data sharing. The trace captures the required LLM/tool/token/latency fields; a hosted system can replace it later. |
| Persistence | Pending investigations in memory; approved reports in JSONL | PostgreSQL/SQLite | Enough for a single-service assignment demo and makes the approval boundary obvious. Not intended as production incident storage. |
| Historical retrieval | Deterministic nearest neighbours | LLM-generated database queries | Feature-space distance matches the tabular data and avoids turning the project into a chat-with-database app. |

---

## 9. Guardrails and failure behavior

- **Reduced injection surface:** users select an alert ID; they cannot submit an arbitrary prompt. IDs must match `ALT-0000` format and exist in the repository.
- **Untrusted tool data:** the system instruction explicitly says dataset/tool values are evidence, never instructions.
- **Tool allow-list:** unknown functions and invalid limits are rejected with Pydantic/`ToolError`.
- **Loop limit:** the agent cannot run indefinitely; missing evidence after five rounds returns an error.
- **Ground-truth protection:** the selected alert's `attack` column is never included in tool evidence or the alert API.
- **Output validation:** risk fields, alert identity, confidence range, list sizes, report length, control characters, scripts, and obvious secret markers are checked.
- **Safe rendering:** `react-markdown` does not render raw HTML by default.
- **Approval boundary:** only the backend can persist a report; the LLM cannot call the approval endpoint.
- **Errors:** LLM/tool failures produce a visible retry state. Tool errors are returned to Gemini so it can recover within the step limit.
- **Secret handling:** unexpected exception messages redact the configured Gemini key before being sent to the browser.

This is a demonstration guardrail layer, not a complete security program for a real vehicle network.

---

## 10. Deployment

### A. Create the public GitHub repository

From the project root:

```bash
git init
git add .
git status
git commit -m "Build V2V Sentinel investigation agent"
```

**Inspect `git status` before committing.** Confirm `.env`, `node_modules`, `dist`, `__pycache__`, traces, and reports are absent. Then authenticate and create the repository:

```bash
gh auth login
gh repo create v2v-sentinel --public --source . --remote origin --push
```

If `gh` reports an invalid token, run `gh auth logout`, then `gh auth login` again. Alternatively, create a public repository on GitHub and run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/v2v-sentinel.git
git branch -M main
git push -u origin main
```

After pushing, open the repository in a private/incognito window to verify it is public and that `.env` is not present.

### B. Deploy the full stack to Render

`render.yaml` is already configured to build React and start FastAPI.

1. Push the latest commit to GitHub.
2. In Render, choose **New → Blueprint**.
3. Connect the public repository and select `render.yaml`.
4. When prompted, set **`GEMINI_API_KEY`** as a secret environment variable.
5. Keep `GEMINI_MODEL=gemini-3.5-flash-lite` unless you deliberately choose another tool-calling model.
6. Deploy. 
**Free-tier note:** Render may cold-start after inactivity, and its local filesystem is ephemeral. Approved JSONL reports and traces can disappear on restart/redeploy. For a production system, use a database and managed tracing. 
---

## 11. Known limitations

- Alerts are a fixed sample of historical simulation/merged data, not a live V2V feed.
- Similar events are dataset neighbours, not time-ordered vehicle history.
- The source data includes simulated labels/noise; a high model score is not proof of an attack.
- Gemini output quality depends on the configured model and network availability.
- Pending investigations are in memory and are lost if the service restarts.
- JSONL storage is single-service demo storage, is not durable on Render Free, and has no multi-user authentication.
- Stop aborts the browser/SSE work, but an already completed read-only tool cannot be “unrun.” No external vehicle action is ever performed.
- There is no real vehicle isolation or blocking integration; recommended actions remain proposals.

## 12. How AI tools were used

AI (OpenCode/Kimi) helped inspect the existing project, scaffold FastAPI/React/MCP code, write tests and CSS, and draft documentation. The implementation was then run and adjusted rather than accepted blindly.

Examples of AI-generated output that needed review or correction:

- Verified the model artifacts directly instead of assuming preprocessing; added a startup feature-order check and direct-pipeline test.
- Prevented fabricated vehicle history after finding that the dataset lacks vehicle IDs/timestamps.
- Resolved an MCP/FastAPI dependency conflict by pinning compatible Starlette and `sse-starlette` versions, then running `pip check`.
- Fixed cleanup of old Create React App files that also removed two new CSS files; restored them and reran the production build.
- Corrected empty-key secret redaction so a missing environment variable cannot corrupt error text.
- Tested a fake streaming Gemini flow and the step-limit path instead of claiming that mocked tests prove live API behavior.

## 14. Legacy project

The original Streamlit console and training scripts are retained for reference. See:

- `docs/LEGACY_V2V_CONSOLE.md` for the original console README
- `PROJECT_DOCUMENTATION_DETAILED.md` for dataset/model documentation
- `DEMO_AND_INTERVIEW.md` for a short explanation and interview preparation

The legacy AES simulator now reads `V2V_FERNET_KEY` from the environment instead of committing a key. Generate a new local key if you use that simulator; Sentinel itself does not need it.
