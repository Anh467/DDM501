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
             ├─ confidence < 0.75 ─► clarify ──────────────────────────────► END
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
| `scripts/improve_router.py` | Failure cases → five candidate prompts → regression gate → Langfuse |
| `eval/failure_cases.jsonl` | 14 disliked and labelled questions that led to router prompt v2 |
| `eval/router_testset.jsonl` | 127 labelled questions (vi/en; easy, confusable, nonexistent policy, action incl. ticket updates, Jira, Confluence) |
| `eval/router_fresh.jsonl` | 98 more questions, never shown to the model that writes the prompt |
| `reports/lab4-langfuse-report.pdf` | Lab 4 report: dashboard, one full trace, scores |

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
| `MODEL_NAME` / `EMBEDDING_MODEL` | `gpt-4o-mini` / `text-embedding-3-small` | Models. OpenAI stops `gpt-4o-mini` on 14 January 2027: set `MODEL_NAME=gpt-6-luna` from then on |
| `DATA_PATH` / `CHROMA_DIR` | `data/company_policies.txt` / `chroma_db` | Knowledge base |
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.75` | Below it the bot asks the user to rephrase. Clear questions get 0.8 or more, vague ones mostly 0.7 |
| `MAX_REWRITES` | `2` | Corrective RAG retry limit |
| `PROMPT_SOURCE` | `langfuse` | `langfuse` (label production) or `local` |
| `ROUTER_PROMPT_VERSION` | `v2` | Local prompt file used when Langfuse has no prompt or is down |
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
python scripts/improve_router.py push --version v2   # once per Langfuse: publish the router prompt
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
The backend uses the router prompt marked `production` in Langfuse. After changing a prompt file,
publish it again: `python scripts/improve_router.py push --version v2`.

## Tests
```bash
pytest -m "not llm"     # offline: routing, graph, Corrective RAG limit, role filter, AG-UI events
pytest -m llm           # real router on OpenAI (needs OPENAI_API_KEY)
ruff check .
```

## Router self-improvement (FR-14, FR-15)
Dislikes, low judge scores and low confidence become failure cases. A person writes down the route
each one should have taken. A stronger model (`gpt-6-sol`, about 0.02 USD per draft) then writes
five prompts. A draft that breaks a question which worked is rejected; of the others, the one that
fixes the most failures is saved. It goes live only when somebody publishes it.

```bash
python scripts/improve_router.py collect             # 👎 / low faithfulness / low confidence → dataset failure_cases
# label expected_output {"route": ...} in Langfuse (or eval/failure_cases.jsonl), then:
python scripts/improve_router.py improve             # saves prompts/router_v2.txt if a draft passes
python scripts/improve_router.py push --version v2   # read the prompt first, this makes it live
python scripts/improve_router.py eval --version v2 --testset eval/router_fresh.jsonl
```

Questions sent to the right agent, `gpt-4o-mini`, 18 December 2026:

| Question set | Keyword rules | Prompt v1 | Prompt v2 |
|---|---|---|---|
| 127 test questions (`router_testset.jsonl`) | 84.3% | 97.6% | 98.4% |
| 98 new questions (`router_fresh.jsonl`) | 53.1% | 76.5% | 86.7% |
| … of these, 44 never name the company | 34.1% | 47.7% | 75.0% |

- **What v1 got wrong.** It sent "How do I tag a release?" to the General Agent, which answered with
  general advice instead of our rules. The 127 test questions hardly contain this kind, so v1 looked
  almost perfect on them.
- **What v2 learnt.** 14 disliked questions from a trial of 48. Of five drafts, two were rejected.
  Asked the same 48 questions again, v2 got 45 likes instead of 33. We asked and rated them
  ourselves; they are not real users.
- **What it costs.** Two general questions that v1 got right now go to the RAG Agent, for example
  "Cách xử lý xung đột trong nhóm dev?".

## Sample query log
Real answers of `gpt-4o-mini` with router prompt v2, as an employee, on 18 December 2026:
```
> Xin chào
Xin chào! Bạn cần giúp gì hôm nay?
[Routed via General Agent]          confidence=1.0

> What is the hotel lodging policy for business travel?
The hotel lodging policy for business travel is as follows:
- Lodging is **not included** in the per diem and is reimbursed separately at the actual cost.
- The reimbursement limit is **up to $250 per night** in standard cities and **up to $350 per
  night** in high-cost cities (Tokyo, Singapore, San Francisco, New York, London).
- Book hotels through the Travel Portal whenever possible; if booked elsewhere, keep the itemised
  hotel invoice [SEC-01].
Sources: [SEC-01] Business Travel and Expenses
[Routed via RAG Agent]              confidence=0.9 retry_count=0

> Bao lâu thì được làm việc từ xa?
Nhân viên có thể yêu cầu làm việc từ xa chỉ sau khi hoàn thành **6 tháng** làm việc tại Tekora (tức
là sau thời gian thử việc và đánh giá đầu tiên) [SEC-02].
Nguồn: [SEC-02] Remote and Hybrid Work
[Routed via RAG Agent]              confidence=0.9 retry_count=0

> Do we have a policy for bringing pets to the office?
Sorry, Tekora's internal handbook has no information about this question. Please check with HR or
your manager.
[Routed via RAG Agent]              confidence=0.9 retry_count=2 (Corrective RAG searched again twice)

> Create a ticket: the login page crashes on Safari
I will create the following Jira ticket in project DEV. Click **Xác nhận** (Confirm) to create it or
**Huỷ** (Cancel) to skip.           (+ preview card)
[Routed via Action Agent]           confidence=1.0

> it doesn't work
I am not sure whether you are asking about Tekora's internal handbook or a general question. Could
you rephrase? For example: "What is the company travel policy?" or "Explain Python decorators".
[Routed via General Agent]          confidence=0.7 needs_clarification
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
   `rag_agent` / `general_agent`) is a nested span; LLM generations carry tokens and USD cost. The
   app sends the exact cost (price table in `app/llm.py`), because Langfuse v2 counts the prompt
   tokens that OpenAI bills at half price as free and does not know new models.
3. After the run the trace gets metadata `route_taken`, `route_confidence`, `route_reason`,
   `router_prompt_version`, `retry_count`, `sources`, `role`, `run_seconds` (and `resume_seconds`
   for the part after an approval, so the wait for the user is not counted) and tags `devmate`,
   `role:*`, `route:*`, `router_prompt:*`. The trace input is the question itself.
4. RAG answers are judged in the background → score `faithfulness` (0–1). The judge's own call is
   not part of the trace.
5. 👍 / 👎 → score `helpfulness` = 1.0 / 0.0 on the same trace. Blocked injections → score `injection` = 1.

If Langfuse is down the chat keeps working (tracing calls never raise), and a like or dislike is
reported as not saved.

Measured on 120 turns: 0.042 USD in total. One question costs about 0.0002 USD on the General Agent,
0.0003 on the Action Agent and 0.0005 on the RAG Agent, and takes 4.8, 3.5 and 5.7 seconds (median).
A RAG question needs 6 model calls when the first search finds the answer, and up to 19 when it ends
in a refusal.

## Experiments
```bash
python scripts/run_eval.py                 # E1–E4, writes eval/results/E*.json + summary_*.md
python scripts/run_eval.py --only E1 --limit 30
```
Results of 18 December 2026, with the Jira simulator. The app ran on `gpt-4o-mini`; the scores of E2
and E4 come from `gpt-5.4-mini`, which is not one of the compared models.

**E1, do we need a model to route?** Yes. On the 127 test questions, keyword rules are right
84.3% of the time and only 59.3% on look-alikes. The LLM router (v1) reaches 97.6%, for
0.00010 USD and 1.6 s per message.

**E2, does Corrective RAG pay off?** 71 questions for the RAG Agent, 10 of them about policies that
do not exist:

| | Made-up answers | Answerable questions refused | Faithfulness | USD per question | Median seconds |
|---|---|---|---|---|---|
| Plain RAG | 1 of 10 | 0.0% | 0.99 | 0.00028 | 4.9 |
| Corrective RAG | 0 of 10 | 0.0% | 0.99 | 0.00049 | 6.3 |

Plain RAG answered the question about the yearly company trip with the rules for business travel.
Corrective RAG said that it has no information, for 1.4 s and 0.0002 USD more per question. Note that
faithfulness does not show this mistake: the made-up answer is faithful, but to the wrong document.

**E3, does prompt v2 break anything?** No. 97.6% → 98.4% on the test questions, 1 fixed,
0 broken. The larger effect is on new questions, see the table above.

**E4, what if `gpt-4o-mini` is gone?** 30 questions per model, 10 for each agent:

| Model | Agent | Quality (0–1) | USD per question | Median seconds |
|---|---|---|---|---|
| gpt-4o-mini | General | 1.00 | 0.00021 | 4.2 |
| gpt-6-luna | General | 1.00 | 0.00009 | 2.7 |
| gpt-4o-mini | RAG | 1.00 | 0.00041 | 4.8 |
| gpt-6-luna | RAG | 1.00 | 0.00034 | 5.7 |
| gpt-4o-mini | Action | 0.90 | 0.00032 | 4.2 |
| gpt-6-luna | Action | 0.91 | 0.00022 | 3.5 |

OpenAI names `gpt-6-luna` as the replacement. It scores the same, costs less on every agent, and only
handbook answers take a little longer. As the router, with prompt v2, it gets 99.2% of the test
questions and 95.9% of the new ones (`gpt-4o-mini`: 98.4% and 86.7%). The switch is one line in
`.env`. `gpt-4o-mini` stays the default for now because every number and picture here comes from it.
