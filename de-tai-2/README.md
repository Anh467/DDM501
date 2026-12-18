# DevMate – Multi-Agent Knowledge Assistant (DDM501 Lab 3 + Lab 4)

*DevMate: A Self-Improving Multi-Agent Knowledge Assistant for Software Enterprises with
Corrective RAG and Self-Hosted LLM Observability.* Internal assistant of the fictional company
**Tekora Software**.

Repository: <https://github.com/Anh467/DDM501>, folder `de-tai-2`.

## Team
| Member | Student ID | Part |
|---|---|---|
| Phan Gia Bảo | 25MS33061 | Knowledge base, router, graph, Corrective RAG, AG-UI backend, router self-improvement |
| Nguyễn Nhật Anh | 25MS33063 | UI, Langfuse tracing & feedback, guardrails, auth, evaluation, README |
| Nguyễn Anh Việt | 25MS33082 | Repository, project plan, presentation |
| Trần Văn Bảo Thắng | 25MS33078 | Code review and fixes, evaluation runs, slides |

## Architecture
```
Gradio (app/ui.py)  ── AG-UI over HTTP SSE ──►  FastAPI /agent (app/server.py)
                                                    │  LangGraph (app/graph.py), MemorySaver per session
                                                    ▼
   START → router (structured output: route, confidence, reason)
             ├─ confidence < 0.6 ─► clarify ───────────────────────────────► END
             ├─ general ─► general_agent (history) ────────────────────────► END
             ├─ rag ─► retrieve (Chroma, role filter) → grade_documents
             │            ▲                               │ relevant → rag_agent (cites [SEC-xx]) → END
             │            └──── rewrite_query ◄───────────┘ none relevant (max 2 rewrites)
             └─ action ─► plan_action ─ create_ticket ─► approve_action (interrupt, Confirm/Cancel)
                                     └ estimate / weekly report ──────► run_action (Jira) → END

Knowledge base (Chroma, one `source` per origin):
  data/company_policies.txt [SEC-xx] · data/docs/ PDF/Word/text [DOC-xxxxx]
  Confluence pages [CONF-<id>] · Jira issues [DEV-123]   (Atlassian Cloud or JSON simulator)
                                                    │
                                Langfuse v2 (docker compose) ◄─ CallbackHandler: nested spans, cost
```

| File | Role |
|---|---|
| `data/company_policies.txt` | Handbook, 13 sections `[SEC-xx]`, each `Access: all` or `manager` |
| `app/database.py` | Section parsing, splitter 500/50, persistent Chroma, idempotent `ingest()`, `retrieve(query, k, role)`, per-source sync (documents, Confluence, Jira) |
| `app/atlassian.py`, `data/mock_atlassian/` | Jira + Confluence: Atlassian Cloud REST client, or JSON simulator when no token |
| `app/loaders.py`, `data/docs/` | Read PDF (`pypdf`), Word `.docx` (`python-docx`), `.txt`, `.md` |
| `app/router.py` | `RouteDecision` (route, confidence, reason), LLM `classify()`, keyword baseline |
| `app/prompts.py`, `prompts/` | Agent prompts; router prompt from Langfuse Prompt Management or `prompts/router_v*.txt` |
| `app/graph.py` | `GraphState`, nodes, Corrective RAG loop, Action Agent with approval, `run_query()` |
| `app/server.py` | AG-UI endpoint `POST /agent` (SSE), tool status per node, resume of approvals, `/admin/*` |
| `app/fake_llm.py` | Offline model: everything runs and is tested without an API key |
| `app/ui.py`, `main.py` | Gradio AG-UI client: streaming, step status, 👍/👎, login, Admin tab |
| `app/observability.py` | Langfuse v2: trace per turn (pre-generated UUID), nested spans, metadata, scores |
| `app/judge.py` | LLM-as-judge: `faithfulness` score on every RAG trace |
| `app/guardrails.py` | PII masking, prompt-injection detection (score `injection`) |
| `app/auth.py`, `data/users.yaml` | Login with bcrypt hashes, roles employee / manager / admin |
| `app/dashboard.py` | Admin numbers from the Langfuse API |
| `scripts/run_eval.py` | Experiments E1–E4 |
| `tests/mock_agui_server.py` | Mock AG-UI backend for UI development |
| `scripts/improve_router.py` | Failure cases → router v2 → regression gate → Langfuse |
| `eval/router_testset.jsonl` | 127 labelled questions (vi/en; easy, confusable, nonexistent policy, action incl. ticket updates, Jira, Confluence) |

## Setup
```bash
cd de-tai-2
uv venv -p 3.11 venv            # or: python3.11 -m venv venv
source venv/bin/activate
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
cp .env.example .env                 # add OPENAI_API_KEY (leave empty = offline mode)
```

### Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | – | Empty = offline fake model + hashing embeddings |
| `MODEL_NAME` / `EMBEDDING_MODEL` | `gpt-4o-mini` / `text-embedding-3-small` | Models |
| `DATA_PATH` / `CHROMA_DIR` | `data/company_policies.txt` / `chroma_db` | Knowledge base |
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.6` | Below it the bot asks the user to rephrase |
| `MAX_REWRITES` | `2` | Corrective RAG retry limit |
| `PROMPT_SOURCE` | `langfuse` | `langfuse` (label production) or `local` |
| `ROUTER_PROMPT_VERSION` | `v1` | Local prompt file used as fallback |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | – / – / `http://localhost:3000` | Lab 4 |
| `AGENT_URL` | `http://localhost:8000/agent` | Endpoint called by Gradio |
| `AGENT_TOKEN` | created by `main.py` | Secret shared by the chat and the backend, see [Who may do what](#who-may-do-what) |
| `DOCS_DIR` | `data/docs` | PDF / Word / text documents; `manager/` subfolder = manager-only |
| `ATLASSIAN_URL` / `ATLASSIAN_EMAIL` / `ATLASSIAN_API_TOKEN` | – | Atlassian Cloud site; empty token = JSON simulator |
| `JIRA_PROJECT_KEY` / `JIRA_ISSUE_TYPE` / `JIRA_JQL` | `DEV` / `Task` / `project = DEV ORDER BY updated DESC` | Tickets created and issues indexed |
| `CONFLUENCE_SPACES` / `CONFLUENCE_MANAGER_SPACES` | `ENG,HR` / `MGMT` | Spaces indexed; the second list is manager-only |

## Run
```bash
docker compose up -d            # Langfuse v2 on http://localhost:3000 (Lab 4)
# first start creates user admin@tekora.local / devmate-admin and keys
# pk-lf-devmate-local / sk-lf-devmate-local -> copy them into .env
python main.py                  # backend :8000 + Gradio http://localhost:7860
# or separately, with the same AGENT_TOKEN in .env for both:
python -m app.server            # backend only
python main.py --ui-only        # Gradio only
```

Call the backend directly (without the token you are an employee, whatever `role` says):
```bash
curl -N http://localhost:8000/agent -H 'Content-Type: application/json' -H 'Accept: text/event-stream' \
  -d '{"threadId":"t1","runId":"r1","messages":[{"id":"m1","role":"user","content":"What is the hotel policy for business trips?"}],
       "state":{},"tools":[],"context":[],"forwardedProps":{"traceId":"0b6c...","sessionId":"t1","role":"employee"}}'
```

## Who may do what
- The chat checks the password and sends `Authorization: Bearer <AGENT_TOKEN>` with every request.
  Only then does the backend believe the `role` and open `/admin/*`. No token means employee
  rights, a wrong token means 401.
- The role filter is part of the vector search, so a manager-only chunk never reaches the model
  for an employee.
- Personal data is masked and prompt-injection phrases are refused in the chat, and again in the
  backend for anyone who calls it directly.
- Every Jira change waits for **Xác nhận** (Confirm). Two confirmations at the same moment run it
  once.

## Jira, Confluence and documents
**Atlassian Cloud.** Create an API token at <https://id.atlassian.com/manage-profile/security/api-tokens>
and fill `ATLASSIAN_URL` (e.g. `https://tekora.atlassian.net`), `ATLASSIAN_EMAIL`,
`ATLASSIAN_API_TOKEN`, `JIRA_PROJECT_KEY` and `CONFLUENCE_SPACES` in `.env`. The account needs
*Browse* + *Create issues* on the Jira project and read access to the spaces. Without a token
DevMate uses the JSON simulator in `data/mock_atlassian/` (created tickets go to
`jira_created.json`, not committed).

- **RAG:** Confluence pages (`CONF-<id>`) and Jira issues (issue key) are indexed at backend
  start-up and on *Đồng bộ Jira và Confluence* in the Admin tab. Pages of
  `CONFLUENCE_MANAGER_SPACES` follow the same role filter as `Access: manager`.
- **Action Agent** (route `action`, label `[Routed via Action Agent]`): `create_ticket`,
  `estimate_effort`, `weekly_report`. Creating a ticket always stops at a preview with
  **Xác nhận / Huỷ**; cancelling creates nothing. The resumed run uses the same Langfuse trace.
- **Documents:** put `.pdf`, `.docx`, `.txt`, `.md` files in `data/docs/` (or
  `data/docs/manager/` for manager-only) and restart, or upload them in the Admin tab. Scanned
  PDFs without a text layer and old `.doc` files are rejected with a message. Uploaded files are
  git-ignored.

```bash
AUTH="Authorization: Bearer $AGENT_TOKEN"             # the value set in .env
curl -s -H "$AUTH" localhost:8000/admin/sources | jq  # chunks per source
curl -s -H "$AUTH" -X POST localhost:8000/admin/sync  # sync Jira + Confluence now
```
After changing `prompts/router_v1.txt`, publish it so the backend uses it:
`python scripts/improve_router.py push --version v1`.

## Tests
```bash
pytest -m "not llm"     # offline: routing, graph, Corrective RAG limit, role filter, AG-UI events
pytest -m llm           # real router on OpenAI (needs OPENAI_API_KEY)
ruff check .
```

## Router self-improvement (FR-14, FR-15)
```bash
python scripts/improve_router.py eval --keyword        # E1 keyword baseline
python scripts/improve_router.py eval --version v1     # E1 LLM router v1
python scripts/improve_router.py push --version v1     # put v1 in Langfuse Prompt Management
python scripts/improve_router.py collect               # 👎 / low faithfulness / low confidence → dataset failure_cases
# label expected_output {"route": ...} in Langfuse (or eval/failure_cases.jsonl), then:
python scripts/improve_router.py improve --push        # v2 accepted only if accuracy ≥ v1 and 0 regressions
```
Results are written to `eval/results/` and shown in the Admin tab. `improve --mine-testset` learns
from the even half of the test set, so quote the **held-out** accuracy it prints, which comes from
the odd half. An accepted prompt is only saved; it goes live after `push --version v2`.

## Sample query log
*(offline fake model; replace with real `gpt-4o-mini` runs before submission)*
```
> Xin chào
Xin chào! Mình là DevMate, trợ lý tri thức nội bộ của Tekora. Bạn cần gì?
[Routed via General Agent]          route=general confidence=0.8

> What is the hotel lodging policy for business travel?
Lodging (hotel / accommodation) is NOT included in the per diem. [SEC-01] ...
📚 Sources: [SEC-01] Business Travel and Expenses
[Routed via RAG Agent]              route=rag confidence=0.95 retry_count=0

> Do we have a policy for bringing pets to the office?
Sorry, Tekora's internal handbook has no information about this question. ...
[Routed via RAG Agent]              route=rag retry_count=2 (Corrective RAG retried twice)
```

## Demo accounts (Gradio login)
| User | Password | Role | Sees |
|---|---|---|---|
| `an.nv` | `employee123` | Nhân viên | Chat, sections `Access: all` |
| `binh.tt` | `manager123` | Quản lý | + manager-only sections (salary, PIP, hiring) |
| `admin` | `admin123` | Admin | + tab Quản trị (dashboard, router improvement, data sources) |

Only bcrypt hashes are stored in `data/users.yaml`; Langfuse receives a SHA-256 `user_id`.
Disable login for local development with `AUTH_ENABLED=false`.

## Observability (Lab 4)
Each chat turn:
1. The UI creates a UUID `trace_id` (kept in `gr.State`) and sends it with `session_id` (one UUID
   per browser tab), `role` and `user_id`.
2. The backend creates the trace with that ID and runs the graph with the Langfuse
   `CallbackHandler`: every node (`router`, `retrieve`, `grade_documents`, `rewrite_query`,
   `rag_agent` / `general_agent`) is a nested span; LLM generations carry tokens and USD cost
   (`gpt-4o-mini` price table built into Langfuse).
3. After the run the trace gets metadata `route_taken`, `route_confidence`, `route_reason`,
   `router_prompt_version`, `retry_count`, `sources`, `role`, `run_seconds` (and `resume_seconds`
   for the part after an approval, so the wait for the user is not counted) and tags `devmate`,
   `role:*`, `route:*`, `router_prompt:*`. The trace input is the question itself.
4. RAG answers are judged in the background → score `faithfulness` (0–1).
5. 👍 / 👎 → score `helpfulness` = 1.0 / 0.0 on the same trace. Blocked injections → score `injection` = 1.

If Langfuse is down the chat keeps working (tracing calls never raise), and a like or dislike is
reported as not saved.

## Experiments
```bash
python scripts/run_eval.py                 # E1–E4, writes eval/results/E*.json + summary_*.md
python scripts/run_eval.py --only E1 --limit 30
```
