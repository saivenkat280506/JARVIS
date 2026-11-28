# Where JARVIS has gaps, and which frameworks can fill them

Researched 28 November 2026. "Measured" means run on this project and this Mac
(M1 Pro, 16 GB, `qwen3.5:4b`). Framework descriptions come from the linked pages.

## Short answer

Do not rebuild JARVIS on LangChain. Fill specific gaps, in this order:

1. ~~Upgrade the LangGraph packages.~~ **Done on 28 November 2026** (see section 1).
2. **Add local embeddings with `sqlite-vec`.** One addition helps routing, memory, documents and tool choice.
3. **Add a semantic turn-detection model** (Smart Turn) so he knows when you have finished speaking.
4. **Add tracing and a test set for understanding**, so accuracy is measured rather than guessed.
5. Later: **MCP** for new integrations, and **LangGraph** for longer multi-step tasks.

## What JARVIS uses today

| Area | Today |
|---|---|
| Orchestration | LangGraph (0.2.76 when reviewed, now 1.2.24) for the tool-using agent only (5 nodes). The voice path (`brain.py`, `router.py`) is hand-written |
| Routing | Regular expressions, then a model "planner" for unclear requests |
| Memory | Up to 50 facts of 200 characters in a JSON file; the latest 30 go into the prompt |
| History | The last few turns, chosen by word-pattern topic detection |
| Documents | None. File search matches names only |
| Tools | 33, all sent to the agent every time |
| Web | One search pass, then one summary |
| Voice turns | Silence timer (0.75 s, 1.5 s after a hanging word) |
| Quality checks | Unit tests. No traces and no scored model evaluations |

## Evidence of the gaps (measured)

**Understanding.** I wrote 20 deliberately varied phrasings. This is a stress sample, not typical use.

- The patterns routed **3 of 20** as intended without the model.
- 3 went to web search instead of weather, news or chat. These would still get an answer.
- 14 went to the planner, which got **10 of 14** right, adding about 1.3 s each.
- The 4 misses became plain conversation, so **the action would not happen**:
  "how's my juice looking", "my sister's name is Anu, keep that in mind",
  "drop Priya a line that I'm late", "what did I tell you about my sister".

**Tool prompt.** All 33 tools make a 3,169-token prompt that takes **6.5 s to read cold**.
Six tools make 908 tokens and 1.95 s. When the prompt is already cached, reading it is
nearly free, and JARVIS re-reads it during idle time to keep it that way.

## Gaps and fixes

| # | Gap | Fill with | Benefit | Effort | Priority |
|---|---|---|---|---|---|
| 1 | Outdated, advisory-flagged packages | LangGraph 1.2.x | Security, newer features | Small to medium | Done |
| 2 | Brittle intent routing | Embeddings + `sqlite-vec` (or `semantic-router`) | Paraphrases work, no model call | Medium | **High** |
| 3 | Shallow memory | Same store, or LangGraph `SqliteStore` | Recall by meaning, no 50-fact ceiling | Medium | **High** |
| 4 | No document knowledge | Same store: retrieval over chosen folders | "What does my PBL report say about…" | Medium | High |
| 5 | Silence-based turn ending | Smart Turn v3.2 | Fewer cut-offs, quicker replies | Medium | High |
| 6 | No tracing or evaluation | Test set first; Phoenix or DeepEval later | Catch regressions | Small | High |
| 7 | All tools every time | Embedding-picked tool groups | Faster cold starts | Small after #2 | Medium |
| 8 | Hand-written integrations | MCP | Calendar, mail and others without custom code | Medium | Medium |
| 9 | One-pass research | LangGraph search-check-refine loop | Better answers to hard questions | Medium | Medium |
| 10 | Multi-step state lost on restart | LangGraph `interrupt()` and checkpoints | Pause, approve, resume | Large | Low for now |

### 1. Package upgrade (done)

An [OSV](https://osv.dev) query for the old versions returned:

| Package | Was | Now | Advisories this resolves (fixed in) |
|---|---|---|---|
| `langgraph` | 0.2.76 | 1.2.24 | CVE-2026-48776 (0.3.15), CVE-2026-28277 (1.0.10) |
| `langgraph-checkpoint` | 2.1.2 | 4.3.2 | CVE-2025-64439, high (3.0.0); CVE-2026-27794 (4.0.0); CVE-2026-48775 (4.1.1) |
| `langgraph-checkpoint-sqlite` | 2.0.11 | 3.1.3 | CVE-2025-67644 SQL injection, high (3.0.1); CVE-2026-71433 (3.1.1); CVE-2026-115883 (3.1.2) |
| `langchain-core` | 0.3.86 | 1.8.5 | CVE-2026-34070, high (1.2.22); CVE-2026-26013, low (1.2.11) |

After the upgrade, OSV reported no advisories for these or their new dependencies. It did
report some for `filelock`, `opentelemetry-api` and `setuptools`, which were outside this change.

- Loading saved checkpoints is now restricted to LangGraph's safe types and JARVIS's own
  tool record (`storage/checkpoint.py`).
- Saved state written by the old version loads on the new one, and the old library could
  still read a copy the new one had written to.
- A copy of the earlier saved state is in the app's data folder as `checkpoints.pre-upgrade.db`.
- To go back: revert `requirements.txt` and `checkpoint.py`, remove
  `tests/test_checkpoint_security.py`, then install the old pinned versions.

### 2–4 and 7. One local retrieval layer

- `sqlite-vec` 0.1.9 is **already installed**. It is still pre-1.0, so pin it
  ([PyPI](https://pypi.org/project/sqlite-vec/)). LanceDB and Chroma are alternatives, but add a
  second storage system for little gain at this size.
- An embedding model is needed, for example `embeddinggemma`, `nomic-embed-text` or
  `qwen3-embedding:0.6b` through [Ollama](https://docs.ollama.com/capabilities/embeddings.md)
  (a download of a few hundred MB; sources disagree on exact sizes).
- The installed SQLite checkpoint package already includes `SqliteStore`.
  [LangGraph's memory guide](https://docs.langchain.com/oss/python/langgraph/add-memory.md)
  describes semantic search through a store `index`, though it shows other databases.
- **Routing:** compare each request with example phrasings per intent. Fall back to the planner
  only when nothing is close. The same similarity score can replace word-pattern topic detection.
- **Tool choice:** LangChain offers
  [`LLMToolSelectorMiddleware`](https://docs.langchain.com/oss/python/langchain/middleware/built-in.md),
  but it spends an extra model call, and a changing tool list loses the cached prompt. Prefer a few
  fixed tool groups chosen by embeddings.

### 5. Turn detection

[Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) judges from the audio whether you have
finished. About 8M parameters (8 MB quantised for CPU), BSD-2 licence, 23 languages including
Hindi, 16 kHz input up to 8 seconds, designed to run after a VAD. It slots in where the silence
timer is today. [Pipecat](https://docs.pipecat.ai/api-reference/server/utilities/turn-management/user-turn-strategies)
and LiveKit offer whole voice pipelines, but adopting one means rewriting the voice loop.

Separately, interruption relies on the browser's echo cancellation plus a text check for his own
words. That has only been tested with simulated audio, and no agent framework solves it.

### 6. Tracing and evaluation

Start with 100 or so real phrasings and the expected action, run as a test. Add a local trace log
of route, tools and timings. If a dashboard is wanted:
[Phoenix](https://arize.com/resources/llm-and-agent-evaluation-platforms/) (Elastic License 2.0)
or [Langfuse](https://langfuse.com/resources/engineering/best-phoenix-arize-alternatives.md)
(MIT core, heavier to host), with DeepEval (Apache 2.0) for scoring. Avoid hosted tracing, which
would send your conversations off the Mac.

### 8. MCP

The Model Context Protocol lets JARVIS use ready-made tool servers.
[`langchain-mcp-adapters`](https://pypi.org/project/langchain-mcp-adapters/) was last released in
August 2026; search results say its role is moving into
[LangChain itself](https://docs.langchain.com/oss/python/releases/changelog) (beta, check before
relying on it). The `mcp` and `fastmcp` packages are the direct route. Treat every third-party
server as untrusted: allow-list tools and keep the approval gate in front of anything that sends,
deletes or pays.

### 9–10. Deeper LangGraph use

[`interrupt()`](https://docs.langchain.com/oss/python/langgraph/interrupts.md) pauses a graph,
saves it through a checkpointer and resumes later; the interrupted step re-runs from its start,
so actions before the pause must be safe to repeat. Good for "draft it, wait for my yes, then
continue". It is a different thing from interrupting JARVIS's speech. Keep instant commands outside
any graph so they stay instant.

## What I would not add yet

- **LangChain agents as a replacement.** The current approval gate and action ledger would need
  to be rebuilt around it.
- **Memory services** ([comparison](https://vectorize.io/articles/best-ai-agent-memory-systems)):
  Graphiti needs a graph database, Mem0's benchmark results are disputed, and `langmem`'s latest
  release is from October 2025. One user's memory fits in SQLite.
- **A separate vector database server.** Unnecessary for a single user.
- **Multi-agent setups.** Each extra agent is more calls on one small model.

## Frameworks will not fix

Model size (wrong details, weak reasoning), screen-clicking "computer use" (needs its own
design and a stronger vision model), and speaker echo.

## Suggested plan

| Step | Work | Done when |
|---|---|---|
| 1 | Upgrade the four packages (done) | All tests pass and approvals still work |
| 2 | Build the phrasing test set and trace log | Baseline accuracy recorded |
| 3 | Embeddings + `sqlite-vec` for routing and memory | Accuracy beats the baseline without slowing instant commands |
| 4 | Document search and tool groups | Answers cite your files; cold tool calls are faster |
| 5 | Smart Turn | Fewer cut-offs with your own voice |
| 6 | First MCP integration (calendar is a good one) | Works behind the approval gate |

## Also read

- [Check Point on the LangGraph checkpointer flaws](https://research.checkpoint.com/2026/from-sqli-to-rce-exploiting-langgraphs-checkpointer/)
- [LangChain v1 release notes](https://docs.langchain.com/oss/python/releases/langchain-v1/index.html)
