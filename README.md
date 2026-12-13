# BRB: tool-aware KV cache eviction for AI coding agents

A coding agent talks to an LLM in turns. The model replies, the agent runs a tool, then it comes
back for the next turn. While the tool runs, the agent's KV cache sits on the GPU doing nothing. When
GPU memory fills up, vLLM throws out the session that has been idle longest (LRU). It has no idea
which agent is about to come back.

BRB makes that choice tool-aware. It learns online how long each tool usually takes and, when memory
runs out, evicts the paused session expected to stay away the longest.

**Report:** [`report/brb_report.tex`](report/brb_report.tex) (PDF built from it).
**Baseline:** vLLM v0.31.0, upstream commit `db9527a4`.

## Main results

Qwen2.5-Coder-14B on one A100, 56 recorded SWE-bench agent sessions replayed at 8 sessions/min,
3 seeds, 2 KV pool sizes. Compared with stock vLLM (LRU) on identical workloads:

- p99 time to first token (TTFT) of returning turns, all seeds pooled: **-55%** (82K-token pool) and
  **-43%** (109K).
- Cache misses: 63 -> 27. A perfect-knowledge oracle gets 9, so 86% of LRU's misses come from its
  eviction order, not from lack of memory.
- BRB closes 89-92% of the gap between LRU and the oracle. Median TTFT and decode speed are unchanged.
- [Continuum](https://arxiv.org/abs/2511.02230), ported to the same vLLM, closes 1-51%. Under
  overload its scheduling wins, and BRB + Continuum gives the lowest tail (p99 9.8 s vs 14.0 s).

## Code layout

| Path | What |
|---|---|
| `third_party/vllm` | vLLM fork (git submodule), branch `brb` on top of v0.31.0: `vllm/v1/core/brb_sessions.py` (pause predictor, eviction order), `vllm/v1/core/brb_continuum.py` (Continuum port), hooks in `vllm/v1/core/block_pool.py` and `vllm/v1/core/sched/scheduler.py` |
| `src/brb/recorder.py` | records agent traces (mini-SWE-agent driven by Claude on SWE-bench) |
| `src/brb/sessions.py` | raw traces -> replay sessions (Qwen tokens, block-hash chains, pauses) |
| `src/brb/replay.py` | replay harness: Poisson arrivals, forced output lengths, recorded tool pauses, Prometheus scraping |
| `src/brb/plan.py` | picks the load and the KV pool sizes from the capacity probes |
| `src/brb/compare.py` | comparison tables: TTFT, recompute, gap closed, job completion time |
| `scripts/run_vllm.sh` | starts the vLLM server (`PROFILE=a100` for the main results) |
| `scripts/emu_run.sh` | one run: restart the server with a policy and KV pool, wait for it, replay |
| `scripts/a100_queue.sh` | the whole experiment, unattended: capacity probes, pool sizing, every run |
| `scripts/misses.sh` | cache misses by pause length and time per output token (report Table 1) |
| `scripts/runpod_setup.sh` | prepares a fresh Runpod pod (packages, environment, model, tests) |
| `src/brb/sim/` | discrete-event simulator used early in the project; not used for the final results |
| `tests/` | pytest; tests that need a GPU or a running server are marked `gpu` |

### Policies

The policy is chosen by environment variables on the **server**:

| Name in results | Server environment | What it does |
|---|---|---|
| `lru` | nothing set | stock vLLM v0.31.0 |
| `remaining` | `BRB_POLICY=remaining` | BRB: evict the session with the longest expected remaining pause |
| `oracle` | `BRB_POLICY=oracle` | same mechanism, using the true pause from the trace |
| `continuum` | `BRB_SCHED=continuum` | Continuum: KV pins, job-level FCFS, its preemption order |
| `remaining+continuum` | `BRB_POLICY=remaining BRB_SCHED=continuum` | both |

The client (the replay harness) sends `session_id`, the next tool's name, and the true pause (read
only by the oracle) through vLLM's `vllm_xargs` request field.

## 1. Requirements

- Linux with an NVIDIA GPU and a driver that supports **CUDA 13** (LMCache 0.5.6, pulled in by the
  environment, needs it; `nvidia-smi` shows the version in its header).
- The main results used one **A100 80GB**. The 14B model in bf16 takes about 30 GB, and the largest
  KV pool (109K tokens at 192 KiB per token) about 21 GB, so a 48 GB GPU also works.
- `git`, `tmux`, `curl`, `jq`, and [uv](https://docs.astral.sh/uv/) (installs Python 3.11).
- About 60 GB of disk (environment ~8 GB, model ~30 GB, traces, results).
- Recording new traces (optional) also needs Docker and an Anthropic API key.

We ran on Runpod (`runpod-torch-v280` template, A100-SXM4-80GB, Secure Cloud). `notes/runpod.md`
is the exact runbook, including SSH setup and automatic pod stop.

## 2. Install

```bash
git clone --recurse-submodules https://github.com/mihirrd/agent-kv-cache.git
cd agent-kv-cache
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv python install 3.11
uv sync                                             # installs the vLLM fork editable, with vLLM's prebuilt kernels
uv run pytest -m "not gpu"                          # fast tests, no GPU needed
```

If you cloned without `--recurse-submodules`, run `git submodule update --init`. The submodule
points to branch `brb` of https://github.com/mihirrd/vllm. Engine changes are Python-only, so
nothing is compiled.

Download the model once (cached in `$HF_HOME`):

```bash
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-Coder-14B-Instruct')"
```

On Runpod, `scripts/runpod_setup.sh 14b` does all of section 2 and checks the driver. It expects the
traces in place first (section 3).

## 3. Traces

The replay reads `traces/sessions/verified.jsonl` and `traces/sessions/multilingual.jsonl`, built
from the raw traces in `traces/raw/verified/` and `traces/raw/multilingual/`. The traces are too
large for git; **they ship in the submission archive**. Unpack them into the repo root so that
`traces/raw/` and `traces/sessions/` exist.

The replay uses a fixed training split of 56 of the 70 sessions (40 Verified, 16 Multilingual).

To rebuild the session files from the raw traces:

```bash
uv run python -m brb.sessions traces/raw/verified traces/sessions/verified.jsonl
uv run python -m brb.sessions traces/raw/multilingual traces/sessions/multilingual.jsonl
```

To record new traces instead (needs Docker and `ANTHROPIC_API_KEY`;
new traces give a different workload, so numbers will differ from the report):

```bash
uv run python -m brb.recorder --n 50 --dataset verified --out traces/raw/verified
uv run python -m brb.recorder --n 20 --dataset multilingual --compiled --out traces/raw/multilingual
```

## 4. Smoke test (about 5 minutes)

Start a server with stock vLLM and a fixed 82K-token pool, then check that replayed prompts tokenise
exactly as recorded, then do a short replay:

```bash
mkdir -p logs
tmux new -d -s vllm0 'PROFILE=a100 NO_LMCACHE=1 NUM_GPU_BLOCKS=5125 ./scripts/run_vllm.sh 2>&1 | tee logs/vllm0.log'
until curl -sf localhost:8000/health; do sleep 3; done; echo up
uv run python -m brb.replay check
uv run python -m brb.replay run --load 8 --seed 0 --warmup 10 --duration 60 --drain 10 --config smoke --cap 82000
cat results/replay/smoke/load8/82000/seed0/summary.json
tmux kill-session -t vllm0
```

`check` should report that every prompt matches; `summary.json` should show `"errors": 0` and
`"output_length_mismatches": 0`.

## 5. Reproduce the main results (about 9.5 GPU-hours)

Each run is 14 minutes: 2 warm-up, 10 measured, 2 drain. The queue restarts the server for every run
(in tmux session `vllm0`, GPU 0), so start it inside its own tmux session and let it go:

```bash
tmux new -d -s exp0 'POLICIES="lru continuum remaining remaining+continuum oracle" scripts/a100_queue.sh nocpu 14b 2>&1 | tee logs/queue.log'
tail -f logs/queue.log
```

What it does:

1. **Capacity probes:** stock vLLM, full KV pool, seed 0, at loads 4, 8, 12, ... sessions/min,
   stopping at the first load that falls behind (`brb.plan load`). In our run loads 4 and 8 kept up
   and 12 did not, so the load is 8.
2. **Pool sizes:** 1.5x and 2x the time-averaged live KV of the full-pool run at that load
   (`brb.plan pools`). Ours: 82,000 and 109,000 tokens.
3. **Comparison:** every policy x both pools x seeds 0, 1, 2 (30 runs).

Decisions are logged in `results/replay/a100-14b-nocpu-plan.txt`. Finished runs are skipped, so
after a crash just start the same command again. To skip steps 1-2 and use the report's operating
point directly (about 7 hours instead of 9.5):

```bash
LOAD=8 POOLS="82000 109000" POLICIES="lru continuum remaining remaining+continuum oracle" \
  scripts/a100_queue.sh nocpu 14b
```

To run one cell by hand (example: BRB at the 82K pool, seed 0):

```bash
BRB_POLICY=remaining NO_LMCACHE=1 PROFILE=a100 \
  scripts/emu_run.sh 0 82000 8 a100-14b-nocpu-remaining --seed 0
```

`emu_run.sh <gpu> <pool tokens|full> <load> <config> [replay args]` restarts the server on that GPU
with the pool fixed and the policy from the environment, waits for it, and replays. Output goes to
`results/replay/<config>/load<L>/<pool>/seed<S>/`: `requests.jsonl` (one line per request, with
TTFT and cached tokens), `metrics.jsonl` (Prometheus scrapes), `summary.json`, `config.json`.

## 6. Tables

```bash
# Report Table 2 (TTFT, recompute, gap closed) and the first two rows of the job completion time
# table: the overloaded cell (82K pool, seed 2) is left out
uv run python -m brb.compare a100-14b-nocpu lru continuum remaining remaining+continuum oracle --skip 82000/seed2

# All cells, including the overloaded one
uv run python -m brb.compare a100-14b-nocpu lru continuum remaining remaining+continuum oracle

# Report Table 1: misses by pause length and time per output token (needs jq), one row per run
scripts/misses.sh results/replay a100-14b-nocpu lru continuum remaining remaining+continuum oracle
```

The report's Table 1 sums `scripts/misses.sh` rows over the five cells other than `82000/seed2`.
Table 3 (the overloaded cell): its p50, p99, share under 1 s and recompute come from the 82K rows of
`brb.compare ... --skip 82000/seed0 --skip 82000/seed1`; first-turn p99 and waiting come from
`summary.json` in each policy's `load8/82000/seed2/`.

## Notes on reproducibility

- A seed fixes session arrivals, which session each arrival replays, and the salts, so every policy
  sees the same workload. GPU timing still varies between runs: expect p99 to move by a few
  hundredths of a second and occasional single-turn differences in miss counts.
- At load 8 the seed-2 workload at the 82K pool overloads the server under every policy; the report
  treats it separately.
- The fork also contains a Turing (RTX 20xx) attention fix used during development. It is off with
  `PROFILE=a100`.
- `PROFILE=emu`, `7b` and `7b1` in `scripts/run_vllm.sh` are the development setups on 2x RTX 2080 Ti
  (`notes/emulation.md`); they are not needed for the main results.
