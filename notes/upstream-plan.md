# Upstreaming BRB to vLLM: plan

Written 2026-11-02. Status: not started. Owner: Mihir.

## Goal

Get tool-aware KV cache eviction into vLLM without asking maintainers to accept a workload-specific
policy in the core. Upstream the smallest general mechanism that BRB needs, prove it costs nothing
when unused, and ship BRB as its first user.

## What goes upstream, what stays out

| Piece | What it is | Destination |
|---|---|---|
| A. Eviction hook | The block pool asks a policy object which cached blocks to evict; stock LRU stays the default and the hot path is unchanged when no policy is set. | Core PR (the one that matters) |
| B. Session hints | A documented way for clients to tag a request with its session and the tool it runs next. Today: `vllm_xargs` keys `session_id`, `program`, `pause_s`. | Small PR, or documented `extra_args` keys |
| C. BRB policy | Remaining-time eviction, orphan-first, pause-history learner and its saved file (`BRB_PAUSE_DB`). | Out-of-tree plugin `vllm-brb` via the `vllm.general_plugins` entry point; in-tree only if maintainers ask |
| Agentic benchmark | Multi-turn sessions with tool pauses, driven from public SWE-bench traces. | Mode in `benchmarks/multi_turn/` |

Stays in our fork only:
- **Continuum port:** it is the authors' work and stays a baseline.
- **Turing SDPA prefill patch:** too niche for upstream.
- **Replay harness, emulator, Runpod scripts.**

## Phase 0: get our own house in order (before talking to anyone)

1. **Finish the evidence.** Complete the Continuum batch (`continuum`, `remaining+continuum`, 14B, load 8,
   pools 82K/109K, 3 seeds). Report all five policies with `brb.compare`, the oracle as a reference line.
2. **Fix unbounded memory growth.**
   - The session table never drops a session: `SessionEviction.sessions` gains an entry per session
     and none are removed.
   - The predictor's per-session keys grow the same way, and Continuum's `first_arrival` and
     `_tool_times` do too.
   - Fix: drop a session when its last turn finishes (no `pause_s`), and age out sessions idle
     past a limit (e.g. 1 h). Add a test that runs 10,000 sessions and checks the table stays small.
3. **Measure hot-path overhead.**
   - Microbenchmark `BlockPool.get_new_blocks` with the hook off, with LRU, and with BRB, at 100s of
     paused sessions.
   - Target: hook off = no measurable change; BRB < 1% of step time at high request rates.
4. **Rebase onto vLLM main.**
   - Our fork is at v0.31.0; upstream PRs target `main`.
   - Rebase the `brb` branch's eviction commits, re-run our tests, and note what moved in
     `block_pool.py` / `scheduler.py`.

Exit: five-policy results written up; memory-growth test passes; overhead numbers in hand; changes
apply cleanly on current main.

## Phase 1: RFC issue

Open a GitHub issue with the repo's RFC template (`.github/ISSUE_TEMPLATE/750-RFC.yml`). Title:
`[RFC][Core] Pluggable KV cache eviction with session hints for agentic workloads`.

Fill the template's fields:
- **Motivation:**
  - Coding agents pause for tools, and LRU evicts sessions that are about to return.
  - Show the A100 results: roughly 2× lower p99 TTFT than stock vLLM, ~90% of the gap to a Belady
    oracle, and the Continuum comparison.
  - Keep claims to what the data supports: one model and one load; the typical (p50) wait does not
    change.
- **Proposed change:**
  - The eviction-hook interface (below).
  - The config flag, how hints arrive, and defaults.
  - That nothing changes when the flag is unset.
- **Alternatives:**
  - Continuum-style TTL pins.
  - CPU offloading (native offloading, LMCache), which is complementary because a policy decides
    what to offload first too.
  - Doing nothing.
- **Feedback period:** two weeks.
- **CC list:** maintainers of the v1 KV cache manager and scheduler (look up current CODEOWNERS for
  `vllm/v1/core/`).

Exit: maintainers agree on the interface shape, or say what they would accept instead. Do not
write PR code before this.

## Phase 2: PR 1, the eviction hook (no behavior change)

Interface sketch, to be adjusted to RFC feedback:

```python
class KVCacheEvictionPolicy(ABC):
    def on_request_added(self, request: Request) -> None: ...
    def on_request_finished(self, request: Request, blocks: list[KVCacheBlock]) -> None: ...
    def on_blocks_allocated(self, blocks: list[KVCacheBlock]) -> None: ...
    def select_victims(self, free_queue: FreeKVCacheBlockQueue, n: int) -> list[KVCacheBlock]:
        """Up to n evictable cached blocks; the pool takes the rest from the LRU end."""
```

Tasks:
1. **Config:** add `CacheConfig.kv_cache_eviction_policy` (`--kv-cache-eviction-policy`, default
   `lru`) and a registry so plugins can register names. Remove every `BRB_*` env var from core
   code.
2. **Self-contained code:** the hook must not import our `brb` package.
3. **Wiring:** call the hook from `BlockPool.get_new_blocks` (the `_brb_get_new_blocks` path) and
   from the scheduler's add/finish points.
4. **Feature coverage:** handle or explicitly reject each of these, with a clear error message:
   - hybrid models with several KV cache groups (start by allowing a single group only),
   - KV connectors and offloading,
   - speculative decoding,
   - async scheduling,
   - data/tensor parallel,
   - prefix blocks shared across sessions,
   - aborted requests.
5. **Tests** in `tests/v1/core/` in their style: LRU parity (the hook set to LRU gives identical
   evictions), victim order, shared-block safety, aborted requests.
6. **Overhead benchmark** results in the PR description.
7. **Hygiene:** `pre-commit` clean (ruff, mypy); `Signed-off-by` on every commit; title like
   `[Core][KV Cache] Add a pluggable KV cache eviction policy`.

Exit: PR merged, or review comments addressed and waiting on maintainers.

## Phase 3: PR 2, session hints

1. **Keys:** standardize request-level hints in `extra_args`: `session_id`, `next_tool` (our
   `program`), and optionally `expected_pause_s`. Validate types; ignore unknown keys.
2. **Docs:** a page under `docs/` on hints for agentic serving, with an OpenAI-client example.
3. **Privacy:** session IDs must not be logged by default (today's `BRB_LOG_SESSIONS` stays debug
   only).

## Phase 4: BRB as a plugin, plus the benchmark

1. **Plugin package:** `vllm-brb`, a pip package registering policy `brb` via `vllm.general_plugins`.
   It contains:
   - remaining-time eviction,
   - orphan-first eviction,
   - the pause learner with optional saved history,
   - session expiry from Phase 0.
2. **Benchmark:** add an agentic mode to `benchmarks/multi_turn/` (`benchmark_serving_multi_turn.py`):
   sessions with recorded tool pauses and Poisson arrivals, reporting returning-turn p50/p99 TTFT
   and job completion time. Ship a small public trace file derived from SWE-bench.
3. **Reproduction:** a README in the plugin repo with the A100 numbers and the exact commands
   (stock vs `--kv-cache-eviction-policy brb`).

## Risks

- **Maintainers may prefer** one combined KV cache/offloading policy interface over a separate
  eviction hook. Mitigation: the RFC offers to fit into whichever interface they prefer.
- **Python on the hot path** may be judged too slow. Mitigation: Phase 0 overhead numbers; keep the
  default path untouched.
- **Overlap with the Continuum authors** if they upstream their scheduler. Mitigation: cite them,
  show the approaches combine (`remaining+continuum`), and keep the hook generic enough for both.
- **Evidence limits:** one model, one load, three seeds. A second model or load before the RFC
  makes the case much stronger if budget allows.
- **vLLM moves fast:** rebase right before each PR, not weeks earlier.

## Rough timeline

| Phase | Effort |
|---|---|
| 0. House in order | 3–5 days |
| 1. RFC and discussion | 1–2 weeks of waiting; little work |
| 2. Eviction-hook PR | 1–2 weeks including review rounds |
| 3. Session hints PR | 2–3 days |
| 4. Plugin and benchmark | 1 week |
