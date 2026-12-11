# V2V Sentinel — simple demo 



“V2V Sentinel investigates suspicious vehicle-network messages. The user selects an alert; Gemini decides which of three read-only tools to call. One tool reads telemetry, one runs my existing Random Forest with its original scaler and feature order, and one finds similar labelled events. The agent returns a Pydantic-validated risk assessment and streams an incident report. A human must approve before the report is saved. I used one custom bounded loop because one agent and three tools did not justify a larger orchestration framework.”

## In demo the following things are shown

1. Select `ALT-0001` and click **Investigate**.
2. Expanded tool results in the execution timeline shown nicely.
3. Explained that the attack score comes from the saved RF, not invented by Gemini.
4. Explained that the table contains similar dataset events, not previous messages from a made-up vehicle ID.
5. The risk card and report streaming were shown.
6. Run another investigation and click **Stop**. 
7. Completed a run and approved it. Show the incident ID. Optionally reject another draft and explain that no file is written.
8. Open `backend/app/model.py` for the feature contract and `backend/app/agent.py` for the five-step loop.


