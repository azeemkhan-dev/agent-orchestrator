# Agent Orchestrator

By Azeem Khan ([connect.azeemkhan@gmail.com](mailto:connect.azeemkhan@gmail.com))

You give it a goal in plain English. It asks a language model to split the goal into steps,
runs the independent steps at the same time as separate agents, stops to ask you before
anything with side effects, and saves its progress after every step so a crashed run can pick
up where it left off.

![Live dashboard: the goal becomes a DAG, an LRU cache and a rate limiter are written in parallel, each file save waits for approval, and a final step compares the designs](docs/demo.gif)

In the demo above, one goal asks for two Python utilities at once: a thread-safe LRU cache
with O(1) get and put, and a token-bucket rate limiter. The planner turns it into four steps.
The two files are written and syntax-checked in parallel, while a calculator step works out
that 50 requests per second is 4,320,000 per day. Both file-writing steps stop for approval
first, and a last step that depends on the other three compares the two designs in a table.

## How a run works

1. **Plan.** The model turns the goal into a DAG of steps, returned as schema-constrained JSON.
   I validate the plan (cycles, unknown steps, unknown tools), and if it's invalid the
   planner gets one chance to fix it.
2. **Run in parallel.** Every step whose dependencies are done starts right away (asyncio,
   capped by a semaphore). Each step is a worker agent with its own tool loop, and tool calls
   made in the same turn run in parallel too.
3. **Ask a human.** Steps marked `requires_approval`, and tools with side effects such as
   `write_file`, wait until someone approves them.
4. **Checkpoint.** The run state is saved after every step changes status. If a run is
   interrupted or partly fails, `orchestrator resume <run_id>` continues it without
   re-running the steps that already finished.
5. **Synthesize.** One last call combines the step results into a single answer.

```
goal ──► planner ──► DAG ──► scheduler ──► worker agents (parallel) ──► synthesis
                      │           │               │
                  validation  checkpoints    tools + approval gates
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
`POST /api/runs/{id}/approvals/{approval_id}`).

To re-record the demo GIF (headless Chrome, with mouse movement and typing at a human pace):

```bash
pip install playwright pillow
python scripts/record_demo.py --out docs/demo.gif   # with `orchestrator serve` running
```

### Tracing

Every run records a tree of timed spans: planning, each step, each attempt, every LLM call
(with its own token counts), every tool call, approval waits and the final synthesis. It
works like OpenTelemetry: the current span lives in a context variable, so steps started as
separate asyncio tasks and tools run with `asyncio.gather` attach to the right parent on their
own. The spans are saved in the run's checkpoint, so a resumed run adds to the same trace.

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

The file tools can't reach outside `--workspace` (default `./workspace`).

## Project layout

```
src/orchestrator/
  planner.py     goal -> validated Plan (structured output + self-correction)
  dag.py         Plan / Step models, validation, topological order
  executor.py    scheduler, worker agent loop, retries, timeouts, synthesis
  tools.py       tool registry and built-in tools
  approval.py    human-in-the-loop approvers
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

## License

MIT. See [LICENSE](LICENSE).

## Author

Azeem Khan. If you have questions, find a bug, or want to talk about the project, email me at
[connect.azeemkhan@gmail.com](mailto:connect.azeemkhan@gmail.com).
