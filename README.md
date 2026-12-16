# Agent Orchestrator

By Azeem Khan ([connect.azeemkhan@gmail.com](mailto:connect.azeemkhan@gmail.com))

You give it a goal in plain English. It asks a language model to split the goal into steps,
runs the independent steps at the same time as separate agents, stops to ask you before
anything with side effects, and saves its progress after every step so a crashed run can pick
up where it left off. When an agent is missing something only you know, it asks you, and
what you tell it is remembered for later runs.

![Live dashboard: the goal becomes a DAG of five steps with roles, two coders write an LRU cache and a rate limiter in parallel after approval, a reviewer checks both files, and a writer compares the designs in a table](docs/demo.gif)

In the demo above, one goal asks for two Python utilities at once, a thread-safe LRU cache
with O(1) get and put and a token-bucket rate limiter, plus a review of both. The planner
turns it into five steps and gives each one a role. A researcher works out with the
calculator that 50 requests per second is 4,320,000 per day, while two coders write and
syntax-check the files in parallel, each after its save is approved. A reviewer then reads
both files, and a writer compares the two designs in a table. Nothing in the run is staged;
only the mouse and typing were scripted for the recording.

## How a run works

1. **Plan.** The model turns the goal into a DAG of steps, returned as schema-constrained JSON,
   and gives each step a role: researcher, coder, reviewer, writer or general. I validate
   the plan (cycles, unknown steps, unknown tools, tools the role isn't allowed), and if it's
   invalid the planner gets one chance to fix it.
2. **Run in parallel.** Every step whose dependencies are done starts right away (asyncio,
   capped by a semaphore). Each step is a worker agent with its own tool loop and the
   instructions for its role, and tool calls made in the same turn run in parallel too.
3. **Ask a human.** Steps marked `requires_approval`, and tools with side effects such as
   `write_file`, wait until someone approves them. An agent can also stop and ask you a
   question when it's missing something only you know, and a step that keeps failing asks
   you for guidance before it gives up.
4. **Re-plan.** If a step still fails, the planner replaces it, and the steps that depended
   on it, with new steps that try another way. The rest of the plan keeps running.
5. **Checkpoint.** The run state is saved after every step changes status. If a run is
   interrupted or partly fails, `orchestrator resume <run_id>` continues it without
   re-running the steps that already finished.
6. **Synthesize.** One last call combines the step results into a single answer.
7. **Remember.** The finished run, and any answers you gave the agents, go into long-term
   memory. The next run with a related goal starts with them, so you don't get asked again.

```
        ┌──────────── long-term memory ◄───────────────────────────────┐
        ▼                                                              │
goal ──► planner ──► DAG ──► scheduler ──► worker agents (parallel) ──► synthesis
                      │           │               │
                  validation  checkpoints    tools, approval gates, questions to you
```

The scheduler is my own code, not LangGraph or another agent framework. It works with
Claude (the default) or Gemini, behind one small `LLM` interface.

## Quick start

You need Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"

# Then pick one provider. Gemini (free API key from Google):
set GEMINI_API_KEY=...            # PowerShell: $env:GEMINI_API_KEY = "..."
set ORCH_PROVIDER=gemini
# ...or Claude (the default provider):
set ANTHROPIC_API_KEY=...         # or run `ant auth login` once

orchestrator run "Compare bubble sort and merge sort, write a merge sort in Python, check it parses, and save it to sort.py"
```

It will ask you to approve the file write. Pass `--auto-approve` if you don't want the prompts.

**Which key should you use?** Whichever you have. I built and ran this project with a Gemini
API key because Gemini has a free tier, so every live run you see here (the demo GIF, the
traces and the examples) used Gemini (`gemini-3.5-flash-lite`). Claude is supported through
the official Anthropic SDK and is the default provider when `ORCH_PROVIDER` isn't set. Its
client is tested with the real SDK talking to a mocked Messages API
([`tests/test_claude.py`](tests/test_claude.py)), including a full run with tool calls, but I
haven't run it against the live API myself.

### With Docker Compose

This starts the dashboard and a Redis server for the checkpoints. You don't need Python
installed for it.

```bash
cp .env.example .env              # then add your Gemini or Anthropic key (see Quick start)
docker compose up --build         # then open http://127.0.0.1:8000
```

The image is built in two stages, runs as a non-root user, and has a health check that also
confirms Redis answers (`GET /api/health`). Redis writes an append-only file to a volume, so
checkpoints survive restarts, and the files the agents write go to a second volume. Keys come
from `.env` at runtime and are never copied into the image. The port is bound to
127.0.0.1 because the dashboard has no login.

CI builds the image and starts the stack on every push. It checks the endpoints, saves a run,
restarts both Redis and the app, and confirms the run is still there
([`scripts/docker_smoke.py`](scripts/docker_smoke.py)).

### Live dashboard

```bash
pip install -e ".[web]"
orchestrator serve               # then open http://127.0.0.1:8000
```

Type a goal and watch it run. The plan is drawn as a DAG, grouped into waves of steps that run
together. Each card lights up while its step runs, tool calls are highlighted, and approvals
pop up as Approve/Deny dialogs. FastAPI streams the events to the browser with Server-Sent
Events (`POST /api/runs`, `GET /api/runs/{id}/events`,
`POST /api/runs/{id}/approvals/{approval_id}`, `POST /api/runs/{id}/questions/{question_id}`).

To re-record the demo GIFs (headless Chrome, with mouse movement and typing at a human pace):

```bash
pip install playwright pillow
# with `orchestrator serve` running
python scripts/record_demo.py --out docs/demo.gif --width 1280 --height 720 --interval 0.1
# with `python scripts/serve_with_failure.py --port 8001` running (see Re-planning)
python scripts/record_demo.py --url http://127.0.0.1:8001 --out docs/replan.gif \
    --width 1280 --height 720 --interval 0.1 --answer "Try again with a simpler version." \
    --goal "Write a Python function word_count(text) that counts words, save it to word_count.py, and have it reviewed for edge cases. Also calculate how many words a 300-page book has at 250 words per page."
```

### Worker roles

The planner works like a supervisor: it gives every step to a specialist. Each role adds its
own instructions to the worker's prompt and limits the tools the step may be given.

| Role | Does | Tools it may use |
|---|---|---|
| `researcher` | Finds facts and says where each came from | `search_docs`, `read_file`, `list_files`, `calculator` |
| `coder` | Writes complete code and checks that it parses | `python_syntax_check`, `read_file`, `list_files`, `write_file`, `calculator` |
| `reviewer` | Checks earlier steps' work; starts with `Verdict: pass` or `Verdict: needs changes` | `python_syntax_check`, `read_file`, `list_files`, `calculator` |
| `writer` | Turns earlier results into prose, using only their facts | `read_file`, `list_files` |
| `general` | Anything else | any tool |

The limit is checked when the plan is validated. If the planner gives a reviewer
`write_file`, the plan is invalid and the error goes back to the planner like any other, so
checking work and changing it stay in separate steps. Every role keeps `ask_human` and
`recall_memory`. Plans saved before roles existed load as `general`, so old
checkpoints still resume.

With Gemini, the goal "write `slugify(title)`, save it to `slugify.py`, and have it
reviewed for edge cases" became two steps: a coder that wrote and syntax-checked the file,
then a reviewer that depended on it, read the file and returned `Verdict: pass` with its
notes.

### Re-planning when a step fails

A failing step first retries, then asks you for guidance. If it still fails, the planner
repairs the plan instead of giving up on that branch:

1. The failed step and every step that depends on it, directly or indirectly, come out of
   the plan. They can't have started, because they were waiting for it.
2. The planner gets the goal, the finished steps with their results, the failed step's
   task, tools and error, any guidance you gave, and the steps that were removed. It returns
   new steps that reach the same outcome another way. They can build on finished steps, so
   nothing that worked is redone.
3. The new steps go through the same checks as a first plan (a valid DAG, known tools,
   tools the role may use), plus two more: no reused ids and no dependency on a removed
   step. A mistake goes back to the planner once for correction.

Steps on other branches keep running while this happens. If the planner finds no other way,
or fails, the plan stays as it was and the dependents are skipped as before.

Each repair is saved in the checkpoint under `replans`: what failed, the error, the removed
steps with their records, and what replaced them. It also shows up as a `replan` span in the
trace, and the final synthesis is told about it so the answer can say what changed. On the
dashboard the DAG is redrawn with the new steps, and finished cards keep their state.

Re-planning is capped at one repair per run by default (`ORCH_MAX_REPLANS`; 0 turns it off),
so a goal that can't be done doesn't loop.

![Re-planning: a coder step fails, asks for guidance, fails again, and the planner replaces it and the steps after it while the finished calculator step keeps its result](docs/replan.gif)

A real step rarely fails on cue, so for this recording the failure is forced.
[`scripts/serve_with_failure.py`](scripts/serve_with_failure.py) starts the dashboard with
every model call of the first file-writing step raising an error. Planning, re-planning,
every other step and the final answer are real Gemini calls. In the recording, `write_code`
fails, asks for guidance, gets "Try again with a simpler version." and fails again. The
planner then replaces it, its reviewer and the summary step with three new steps. The
calculator step had already finished, so it keeps its result and isn't redone, and the run
ends as `done`.

### Escalation: agents that ask you

Approvals are yes/no and fixed in advance. Escalation is the agent's own call. Every worker
has an `ask_human` tool for when it can't finish the step well without something only you
know: a missing requirement, or a choice that changes the result. In the terminal the
question appears as a prompt; in the dashboard it opens a dialog with a text box, and the
step's card says "question for you". An empty answer (or an unattended run with
`--auto-approve`) tells the agent to carry on with its best guess and say what it assumed.

A step can also escalate when it fails. Once its retries are used up, it asks you what to do
before it gives up, and shows you the error. If you reply with guidance ("use the v2
endpoint", "skip the header row"), the step gets one more attempt with your guidance added
to its prompt. If you leave it empty, the step fails, and re-planning (above) gets a chance
to replace it.

Two details took some care:

- **The step timeout stops while you think.** A step has 300 seconds by default, and a
  person may take longer than that to answer. The timeout is paused while a question is
  open and resumes with the time that was left, so a slow answer doesn't time out the step
  and then ask the same question again on the retry. The model's own work still counts.
- **Waiting doesn't hold a worker slot.** The question after a failure is asked outside the
  parallelism limit, so other steps keep running while one waits for you.

Every question and answer is saved in the step's checkpoint (`escalations`), and the waits
show up in the trace and on the dashboard timeline. `ORCH_ASK_HUMAN=false` turns off both
kinds; `ORCH_ESCALATE_ON_FAILURE=false` turns off only the question after a failure.

### Long-term memory

Checkpoints let one run survive a crash. Memory carries what was learned from one run to the
next. Two kinds of entries are saved in `.memory/memory.json`:

- **Finished runs:** the goal and the final answer. Only runs that finished with status
  `done` are saved. A partial answer ("the file wasn't written") would mislead later runs.
- **Your answers:** every question an agent asked you, with your answer.

When a run starts, its goal is searched against memory with BM25, the same keyword scorer
the document search uses, so memory needs no extra packages or models. The top 3 matches go
to the planner and to every worker, labeled as background notes that may be out of date. An
entry is only recalled if it shares at least two meaningful words with the goal, so another
goal that merely starts with "write" doesn't pull it in. Workers also get a `recall_memory`
tool to search memory with their own query.

In a real run with Gemini, I asked for a `format_price` function and the agent asked me
which currency and number format to use (I said euros, `1.234,50 EUR`). The next run asked
for a `format_discount` function "formatted the way our shop shows prices". It recalled the
earlier run and my answer, didn't ask again, read `price.py` and built on `format_price`, so
`format_discount(1500, 20)` returns `1.200,00 EUR`.

```bash
orchestrator memory list                # newest first
orchestrator memory search euro format  # what a run would recall
orchestrator memory forget <id>         # remove one entry; `clear` removes all
```

The dashboard lists memory below the final answer (`GET /api/memory`). Set `ORCH_MEMORY_DIR`
to an empty value to turn memory off. In Docker Compose it lives on its own volume.

This is deliberately simple: one JSON file, keyword search, and no summarizing or forgetting
policy beyond a 1,000-entry cap. It works for one person's runs. A shared server with many
users would want a per-user store and embedding search.

### Tracing

Every run records a tree of timed spans: planning, each step, each attempt, every LLM call
(with its own token counts), every tool call, approval waits, questions to you and the final
synthesis. It works like OpenTelemetry: the current span lives in a context variable, so steps
started as separate asyncio tasks and tools run with `asyncio.gather` attach to the right
parent on their own. The spans are saved in the run's checkpoint, so a resumed run adds to the same trace.

```bash
orchestrator trace <run_id>                     # timing tree with tokens per LLM call
orchestrator trace <run_id> --chrome trace.json # open in ui.perfetto.dev or chrome://tracing
```

A real run with Gemini looks like this (trimmed). The two steps at +1.63s ran at the same time:

```
5.6s wall clock, 5.11s of step work, 10 LLM calls (2,992 in / 701 out tokens), 4 tool calls, 0 errors

+  0.00s    5.60s  run
+  0.01s    1.62s    plan
+  0.01s    1.62s      llm  (332 in / 332 out)
+  1.63s    1.43s    step: write_palindrome_code
+  1.65s    1.41s      attempt 1
+  1.65s    0.96s        llm  (199 in / 131 out)
+  2.61s    0.00s        tool: write_file
+  2.62s    0.45s        llm  (353 in / 14 out)
+  1.63s    1.65s    step: calculate_expression
...
+  5.11s    0.49s    synthesis
```

The dashboard draws the same spans as a live timeline, one row per step, with a link to
download the trace. Span times come from the high-resolution performance counter, because
`time.time()` on Windows only ticks every 15.6 ms and would flatten short tool calls to zero.

### Checkpoints in Redis

By default each run is checkpointed to a JSON file in `.checkpoints/`. Point it at Redis
instead and any process that can reach the same Redis can resume a run, for example a second
dashboard instance, or a new container after a crash:

```bash
pip install -e ".[redis]"
set ORCH_REDIS_URL=redis://localhost:6379/0
set ORCH_REDIS_TTL_S=604800       # optional: finished runs expire after 7 days
orchestrator run "..."
```

Each run is one Redis key (`orch:run:<run_id>`) holding the run state as JSON. A Redis `SET`
replaces the whole value at once, so nobody reads a half-written checkpoint. Runs still in
progress never expire. The same test suite runs against both stores: locally with an
in-memory fake Redis, and in CI against a real Redis 7 server.

### Document search (hybrid RAG)

```bash
pip install -e ".[rag]"
orchestrator ingest path/to/docs     # .txt, .md and .pdf; builds .rag_index/
orchestrator run "According to our docs, how do we rotate API keys?"
```

Once an index exists, the agents get a `search_docs` tool. It combines two kinds of search:

- BM25 keyword search over an inverted index. The tokenizer keeps identifiers such as
  `CVE-2021-44228`, `IL-6` and `TP53` whole, so they match exactly, and also indexes their parts.
- Dense vectors from `BAAI/bge-small-en-v1.5` (ONNX, on the CPU), stored in Qdrant local mode.

The top 100 results from each are merged with Reciprocal Rank Fusion and grouped by document.
A cross-encoder can re-rank the top 20 as well, but it's off by default: the model is an extra
download, and on the benchmark below it made results worse. To turn it on, set
`ORCH_RAG_RERANK=Xenova/ms-marco-MiniLM-L-6-v2`.

### Retrieval benchmark (BEIR SciFact)

I measured retrieval on the test split of [BEIR](https://github.com/beir-cellar/beir) SciFact:
5,183 scientific abstracts and 300 claims with relevance judgments. Each abstract is indexed as
one document.

| System | nDCG@10 | Recall@10 | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.671 | 0.791 | 0.896 | 0.640 |
| Dense (`bge-small-en-v1.5`) | **0.722** | 0.840 | 0.955 | **0.689** |
| Hybrid (BM25 + dense, RRF k=60) | 0.718 | **0.844** | **0.962** | 0.685 |
| Dense + re-ranker | 0.706 | 0.832 | 0.955 | 0.672 |
| Hybrid + re-ranker | 0.702 | 0.839 | 0.962 | 0.667 |

BM25 lands close to the 0.665 nDCG@10 that BEIR publishes, which is a good sign the evaluation
code is right. Dense retrieval beats BM25 by 7.5% nDCG@10 on this dataset.

Hybrid finds slightly more of the relevant documents than dense alone (Recall@10 +0.5%,
Recall@100 +0.7%, and Recall@10 +1.6% on the 152 queries that contain an acronym or ID), but it
ranks them slightly worse (nDCG@10 −0.5%).

The re-ranker hurts: nDCG@10 drops 2.2% on dense and 2.6% on hybrid. It re-orders the top 20
with `Xenova/ms-marco-MiniLM-L-6-v2`, a cross-encoder trained on web search queries, and that
doesn't carry over well to scientific claims. That's why it ships disabled.

The full tables, including the acronym/ID queries, are in
[`results/scifact.md`](results/scifact.md). Raw numbers and run settings are in
[`results/scifact.json`](results/scifact.json). To reproduce:

```bash
pip install -e ".[rag]"
python scripts/download_beir.py scifact
python -I scripts/benchmark_beir.py --dataset data/beir/scifact \
    --rerank-model Xenova/ms-marco-MiniLM-L-6-v2
```

On my laptop CPU (4 cores, 8 threads), the first run took about an hour to embed the corpus and
about 50 minutes to re-rank, roughly 0.25 s per query–document pair. Embeddings and re-ranker
scores are cached in `data/cache`, so a rerun finishes in about a minute, and an interrupted
run resumes where it stopped. Leave out `--rerank-model` to skip re-ranking.

### Switching between Gemini and Claude

The planner and executor only talk to one `LLM` interface, so the model provider can be
swapped with one setting. `gemini.py` adapts Google's API to that interface: tool calls, function responses,
JSON schema output, thought signatures, and backing off when the free tier's rate limit hits.

```bash
pip install -e ".[gemini]"
set GEMINI_API_KEY=...            # PowerShell: $env:GEMINI_API_KEY = "..."
set ORCH_PROVIDER=gemini          # optional: ORCH_MODEL=gemini-2.5-pro
orchestrator run "..."
```

With Gemini, two steps run at once by default (`ORCH_MAX_PARALLEL`) to stay under the free-tier
limits. With Claude it's four. To go back to Claude, remove `ORCH_PROVIDER` (or set it to
`claude`) and set `ANTHROPIC_API_KEY`.

## Built-in tools

| Tool | What it does |
|---|---|
| `calculator` | Arithmetic, evaluated by walking the AST (never `eval`) |
| `python_syntax_check` | Checks that generated code parses, without running it |
| `read_file`, `list_files` | Read from the workspace folder |
| `write_file` | Write into the workspace folder; needs approval |
| `ask_human` | Ask you a question and wait for the answer (every step has it) |
| `recall_memory` | Search notes from earlier runs (every step has it when memory is on) |

The file tools can't reach outside `--workspace` (default `./workspace`).

## Project layout

```
src/orchestrator/
  planner.py     goal -> validated Plan (structured output + self-correction), re-planning
  dag.py         Plan / Step models, validation, topological order
  roles.py       worker roles: instructions and tool limits per role
  executor.py    scheduler, worker agent loop, retries, timeouts, escalation, re-planning,
                 synthesis
  tools.py       tool registry and built-in tools
  approval.py    human-in-the-loop: approvals and questions (terminal, auto)
  memory.py      long-term memory across runs (JSON file + BM25 recall)
  checkpoint.py  run state + file and Redis checkpoint stores
  tracing.py     spans, LLM call tracing, Perfetto export, timing tree
  llm.py         LLM interface + Claude client (adaptive thinking, effort, refusal fallback)
  gemini.py      Gemini adapter for the same interface
  web.py         FastAPI service + live dashboard (static/index.html)
  rag/           BM25, embeddings, RRF, re-ranker, hybrid index on Qdrant, ingest, metrics
  cli.py         command line
scripts/         BEIR download + retrieval benchmark, demo GIF recorder, Docker smoke test
Dockerfile       two-stage image, non-root, health check
docker-compose.yml  app + Redis with persistent volumes
results/         benchmark outputs (JSON + Markdown)
tests/           offline tests against a fake model (no API key needed)
```

## Development

```bash
ruff check .
mypy
pytest
```

CI runs all three on Python 3.11, 3.12 and 3.13, with a real Redis server for the checkpoint
tests, and a second job builds the Docker image and smoke-tests the Compose stack.

## Roadmap

- [x] DAG planning, parallel execution, retries and timeouts
- [x] Human-in-the-loop approvals, checkpoint and resume
- [x] FastAPI service with streamed run events and a live DAG view
- [x] Hybrid RAG tool (BM25 + dense + RRF) on Qdrant, with `orchestrator ingest`
- [x] Cross-encoder re-ranking (measured; off by default because it hurt on SciFact)
- [x] Retrieval benchmark: recall@k, MRR and nDCG on BEIR SciFact, reproducible with one command
- [x] Redis checkpoint store
- [x] Tracing: span tree per run, CLI view, Perfetto export, live dashboard timeline
- [x] Docker Compose (app + Redis), built and smoke-tested in CI
- [x] Escalation: agents ask the human (`ask_human`), failing steps ask for guidance
- [x] Long-term memory across runs, recalled by the planner and workers
- [x] Specialist workers: the planner assigns roles (researcher, coder, reviewer, writer)
- [x] Re-planning when a step fails: the failed branch is replaced, capped per run

## License

MIT. See [LICENSE](LICENSE).

## Author

Azeem Khan. If you have questions, find a bug, or want to talk about the project, email me at
[connect.azeemkhan@gmail.com](mailto:connect.azeemkhan@gmail.com).
