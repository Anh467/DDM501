# CLAUDE.md – DevMate (DDM501 Lab 3 + Lab 4)

Shared rules for everyone (and Claude Code) working in `de-tai-2/`. Spec: "DevMate – Tài liệu
yêu cầu dự án". **When this file or the spec conflicts with the original lab PDFs, the PDFs win.**

## Run
```bash
uv venv -p 3.11 venv && source venv/bin/activate && uv pip install -r requirements.txt
cp .env.example .env            # empty OPENAI_API_KEY = offline fake model
python scripts/improve_router.py push --version v2   # once per Langfuse: publish the router prompt
python main.py                  # backend :8000 + Gradio :7860
pytest -m "not llm"             # offline tests, no key needed
ruff check .                    # must pass before every merge
```

## Hard constraints (never break)
- Folder layout of the lab: `data/`, `app/{config,database,graph,ui}.py`, `main.py`,
  `tests/test_routing.py`, `README.md`, `requirements.txt`.
- `data/company_policies.txt`: travel $150/day + lodging, remote (6 months, hybrid 2 days
  onsite), equipment (M3 MacBook Pro, 3 years). Sections `## [SEC-xx] Title` + `Access: all|manager`.
- Splitter 500/50, persistent Chroma. State = TypedDict with messages, query, context, route,
  response. Router = structured output, labels `rag` / `general`. Graph compiled with `MemorySaver`.
- UI label on every answer: `[Routed via General Agent]` / `[Routed via RAG Agent]` /
  `[Routed via Action Agent]` (extension FR-17).
- Every Jira write (create, update, delete) goes through the approval interrupt (FR-18); never
  change Jira without the user's confirmation; only managers/admins may delete. Tests never
  call a real Atlassian site.
- Langfuse **v2** only: image `langfuse/langfuse:2`, SDK `langfuse<3`. This forces
  LangChain 0.3 / LangGraph 0.6 (SDK v2 imports `langchain.callbacks`). Do not upgrade.
- Trace metadata must contain `user_id`, `session_id`, `tags`, `route_taken`.
- Never commit `.env`, `venv/`, `chroma_db/`.

## Code style
PEP 8 via ruff (line 100, Google docstrings, type hints on all functions). Every module, class
and function has a docstring. Read settings only through `app.config.get_settings()`.
Tests that call OpenAI are marked `@pytest.mark.llm`; everything else must run offline.

## Ownership (one person edits a file; ask before touching the other's files)
| Bảo | Nhật Anh |
|---|---|
| `app/atlassian.py`, `app/loaders.py`, `data/mock_atlassian/`, `tests/test_integrations.py`, `tests/test_action.py`, `data/company_policies.txt`, `app/database.py`, `app/router.py`, `app/prompts.py`, `prompts/`, `app/llm.py`, `app/fake_llm.py`, `app/graph.py`, `app/server.py`, `tests/test_routing.py`, `tests/test_database.py`, `tests/test_server.py`, `eval/router_testset.jsonl`, `eval/router_fresh.jsonl`, `eval/failure_cases.jsonl`, `scripts/improve_router.py` | `main.py`, `app/config.py`, `app/ui.py`, `app/observability.py`, `app/guardrails.py`, `app/auth.py`, `app/judge.py`, `app/dashboard.py`, `data/users.yaml`, `tests/mock_agui_server.py`, `docker-compose.yml`, `tests/test_observability.py`, `tests/test_auth.py`, `tests/test_guardrails.py`, `tests/test_ui.py`, `tests/test_dashboard.py`, `scripts/run_eval.py`, `tests/test_eval.py`, `README.md` |


Branches: `bao/...`, `nhatanh/...`; merge to `main` at tags `v1.0-lab3`, `v1.0-lab4`, `v2.0-devmate`.

## Interface contract (section 8.1, keep in sync with the spec)
```python
# app/database.py
retrieve(query: str, k: int = 4, role: str = "employee") -> list[Document]
# metadata: section_id, title, access ("all" | "manager"); roles: employee, manager, admin

# app/graph.py
run_query(query, session_id, role="employee", callbacks=None, metadata=None,
          resume=None) -> dict          # resume={"approved": bool} answers a ticket approval
#   keys: response, route, label, confidence, reason, sources, retry_count,
#         needs_clarification, prompt_version, action, pending_action
classify(query, history=None) -> RouteDecision(route, confidence, reason)
route_label(route) -> "[Routed via ... Agent]"

# app/observability.py
new_trace_id() -> str
get_callback(trace_id, session_id, user_id, tags, metadata) -> CallbackHandler | None
log_feedback(trace_id, value) -> bool
update_trace(trace_id, metadata=None, tags=None, query="") -> bool   # see below
is_reachable() -> bool               # log_feedback returns False when Langfuse is down
log_score(trace_id, name, value, comment=None) -> bool     # faithfulness, injection
add_exact_cost(handler) -> handler   # sends the real cost: Langfuse v2 ignores cached tokens

# app/llm.py
get_chat_model(name="") -> BaseChatModel   # default MODEL_NAME
cost_usd(model, usage) -> (input, output) | None           # one price table: PRICES

# app/guardrails.py   mask_pii(text) -> str ; detect_injection(text) -> bool
# app/auth.py         authenticate(username, password) -> bool ; get_user(username) -> User
```

**Addition `update_trace`:** the route is only known after the router runs, but the
callback is created before. `app/server.py` calls `observability.update_trace(...)` (if it
exists) after each run with `route_taken`, `route_confidence`, `route_reason`,
`router_prompt_version`, `retry_count`, `sources`, `role`, and tags `route:<r>`,
`router_prompt:<v>`. Implementation: `Langfuse().trace(id=trace_id, metadata=..., tags=...)`.
It also writes `input = {"query": ...}` (a resumed approval would replace the question) and
`run_seconds` / `resume_seconds`.

### AG-UI wire format (`POST /agent`, SSE)
Header `Authorization: Bearer <AGENT_TOKEN>`: without it the caller has employee rights and
`/admin/*` answers 401. The UI shows `result.response` of `RUN_FINISHED`, not the streamed draft.
Request = AG-UI `RunAgentInput` (`threadId`, `runId`, `messages`, ...) plus `traceId`,
`sessionId`, `role`, `userId` in `forwardedProps` (or top level). Events, in order:
`RUN_STARTED` → for each step (`router`, `retrieve`, `grade_documents`, `rewrite_query`):
`TOOL_CALL_START` (toolCallName = node) / `TOOL_CALL_ARGS` / `TOOL_CALL_END` /
`TOOL_CALL_RESULT` (JSON summary) → `TEXT_MESSAGE_START` / `TEXT_MESSAGE_CONTENT`* /
`TEXT_MESSAGE_END` → `RUN_FINISHED` with `result = {route, label, confidence, reason, sources,
retry_count, needs_clarification, prompt_version, action, pending_action, trace_id}`; or
`RUN_ERROR {message, code}` (e.g. `BLOCKED_INPUT`, `NOTHING_TO_RESUME`). Steps also include `plan_action` / `run_action`. A paused ticket
is answered with a request on the same thread carrying `forwardedProps.resume = {"approved": bool}`.
