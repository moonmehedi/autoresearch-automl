# Reproduction context and decisions

Read this first if you are a new Claude session picking up this work. It records what the user wants, what has been verified, and why each decision was made.

## Goal

Faithfully reproduce the paper "Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on autoresearch" (Ferreira et al., arXiv 2603.24647), including both:

- Karpathy's autoresearch (the training task and the "Karpathy Agent" baselines)
- Centaur (the paper's CMA-ES + LLM hybrid)

"Faithful" means the same hardware class, the same protocol and comparable numbers. The user explicitly chose this over a cheaper approximation.

## Repo layout (verified by reading)

- `/home/moon/auto_research/autoresearch-automl/` is the paper's repo. It is not a git repo at the top level of `/home/moon/auto_research`, but it has its own `.git`.
- `autoresearch-automl/autoresearch/` is a git submodule (`ferreirafabio/autoresearch`, a fork of Karpathy's). It holds `prepare.py`, `train.py` and `program.md`. There is no separate Karpathy repo to clone.
- Centaur is a backend (`autoresearch_automl/backends/centaur_backend.py`), described in `centaur.md`. It is not a separate repo.
- The paper PDF is in the repo root. The README holds the results table and the CLI usage.
- CLI entry point: `python -m autoresearch_automl.cli run --backend <name> ...`. Backends: random, optuna (TPE), cma_es, smac, llambo, llambo_original, karpathy_agent_hps, karpathy_agent, centaur, plus `*_claude_code` variants.
- The `slurm/` scripts hard-code the author's cluster paths (`/work/dlclarge1/ferreira-...`). Use them as the reference for flags, not to run directly.

## Paper protocol (from README and slurm/exp2_*.sh)

- One H200 GPU. 5 minutes per trial. Minimise val_bpb.
- 24 hours of GPU training time per run, 3 seeds (0, 1, 2) per method.
- Training subprocess capped to ~76 GB VRAM via `CUDA_MEM_FRACTION=0.543`. The LLM server shares the GPU via vLLM `--gpu-memory-utilization`.
- Flags used in the scripts: `--budget-max 300 --time-budget 86400 --resume --results-dir <dir>`. Centaur adds `--llm-ratio 0.3`.
- LLM: Qwen3.5-0.8B and 27B, served by vLLM with thinking disabled (`--default-chat-template-kwargs {"enable_thinking":false}`). Frontier models were Gemini 3.1 Pro and Claude Opus 4.6 through APIs.
- Failed trials are reported as `val_bpb=100.0`.
- Expected baseline on an H200: val_bpb ≈ 0.991.

## Machine state (verified)

- Local GPU: NVIDIA RTX PRO 5000 Blackwell, 48 GB, compute capability 12.0.
- Done and working: `uv` installed, outer venv `.venv` created, `uv pip install -e ".[dev,all]"` run, `autoresearch/` deps installed by `uv sync` (own `.venv` in `autoresearch/`), `prepare.py` data and tokenizer prep completed.
- `uv run train.py` builds the model (50.3M params) and then **fails** with `CUDA error ... flash_fwd_launch_template.h:192: no kernel image is available for execution on the device`.

## The blocker and the decision

**Cause.** `autoresearch/train.py` lines 26-30 load prebuilt FlashAttention-3 from the HF Hub through the `kernels` package. It uses `varunneal/flash-attention-3` for compute capability (9, 0) and `kernels-community/flash-attn3` otherwise. The user's GPU is (12, 0), and the prebuilt binary has no sm_120 kernel.

**Options considered.**

1. Replace FA3 with `F.scaled_dot_product_attention` plus an explicit sliding-window mask for the SSSL window pattern. It runs locally but changes the speed and therefore what the 5-minute budget buys. Results would not be comparable to the paper.
2. Hunt for an sm_120-compatible FA build. Uncertain, and the speed would still differ from the paper's.
3. Use a Hopper GPU (H100 or H200).

**Decision: option 3.** Run on a Hopper GPU, ideally an H200, since the paper capped training VRAM at ~76 GB to match an H100.

**Why.** The user wants a faithful reproduction. The 5-minute wall-clock budget makes results depend directly on hardware throughput, and the repo's own README says the baseline moved from about 1.008 to 0.991 just from GPU power throttling. Any code or hardware change that alters speed breaks comparability with the paper's numbers. Running unmodified `train.py` on Hopper is the only route that keeps the experiment unchanged. The local 48 GB card also could not host Qwen3.5-27B (about 76 GB with training alongside) in any case.

## Standing constraints from the user

- **Do not change or write code** unless the user says so explicitly. So far all work has been read-only commands and advice. Do not patch `train.py` to work around the Blackwell problem. That is the rejected option 1.
- Keep the user's email and project details out of any external requests.

## Next steps (not done yet)

1. Get access to an H100 or H200 (cloud rental or cluster). Clone or copy the repo there, including the submodule (`git submodule update --init --recursive`).
2. Repeat the setup: `uv venv --python 3.12`, `uv pip install -e ".[dev,all]"`, then in `autoresearch/` run `uv sync` and `uv run prepare.py --num-shards 10 --download-workers 8`.
3. Run `uv run train.py` as the sanity check and confirm val_bpb ≈ 0.991.
4. Smoke test: `python -m autoresearch_automl.cli run --backend random --trials 2 --seed 0`.
5. Run the methods with the paper's flags. Reference scripts: `slurm/exp2_classical.sh`, `slurm/exp2_centaur.sh`, `slurm/exp2_karpathy_agent.sh`, `slurm/exp2_llm.sh`. Start with the cheap ones (random, TPE, CMA-ES, Centaur with 0.8B) before the 27B and frontier-model runs.
6. Compare against the README results table.

## Open items to check before relying on them

- Whether the HPO runner launches `train.py` with the `autoresearch/.venv` interpreter or the outer venv's interpreter. If it uses the outer one, install the Karpathy dependencies there too. Check `autoresearch_automl/core/` (read-only).
- Cost: the full paper is roughly 9 methods × 3 seeds × 24 GPU-hours. The user has not yet decided how much of that to run. A reduced plan is classical methods plus Centaur-0.8B with 1 seed.
- Which LLM variants the user wants (0.8B only, 27B, or the Gemini and Opus API runs).

---

## UPDATE (supersedes the "Decision: option 3" and "Next steps" above)

**The user changed course.** They will NOT rent a Hopper GPU. New goal: run CMA-ES, Centaur and Karpathy Agent (Code) on their own 48 GB Blackwell GPU and compare the methods **against each other** under the same 5-minute trial and the same total time budget. Matching the paper's absolute numbers no longer matters. The user explicitly authorised editing the Karpathy submodule files for this.

**Why this is still a valid experiment.** Every method runs the same `train.py` on the same GPU with the same budget, so the comparison between methods is fair. Only the comparison to the paper is lost.

**Chosen budget plan:** 8 hours per run with 2-3 seeds, preferred over 24 hours with 1 seed. One seed cannot separate methods (the paper's gaps are about 0.002-0.004). Use `--time-budget 28800`. Do not go much shorter. CMA-ES needs enough trials to get going in 14 dimensions.

### Change made (done and tested)

In `autoresearch/train.py` (the submodule; `git diff` there shows it), FlashAttention-3 (`kernels.get_kernel`) was replaced by PyTorch `flex_attention` with a causal sliding-window block mask. The mask is equivalent to the original `window_size=(w, 0)` (attend where `q-w <= k <= q`). Block masks are cached in `_BLOCK_MASKS` and pre-built just before `torch.compile(model)`.

**FREEZE THIS FILE.** Do not alter the attention implementation once real runs start, or the runs are not comparable.

### Test results on the user's GPU

- Run with `env -u VIRTUAL_ENV uv run train.py` from inside `autoresearch/`. The `env -u` stops uv warning about the outer venv.
- With the default `DEVICE_BATCH_SIZE=128`: **CUDA OOM** (needs more than about 46 GB; the logits tensor alone is 8 GB in fp32). This is expected on 48 GB. In the HPO, such trials are recorded as `val_bpb=100`, so out-of-memory failures are part of the search landscape here.
- With `DEVICE_BATCH_SIZE=64` (tested on a throwaway copy, deleted afterwards): **works.** val_bpb = **1.1732**, about 328K tokens/s, 199 steps, peak VRAM 37.4 GB, 365 s total.

### Important consequences

- **This GPU is about 5x slower than the paper's H200** (about 328K against about 1750K tokens/s). The 5-minute budget therefore buys far less training, and val_bpb is about 1.17 where the paper's baseline is about 0.99. Compare methods only against each other, never against the paper.
- The default config (batch size 128) OOMs here, so the paper's default starting point is infeasible. That affects the OOM rates of all methods equally. A sensible next decision: either keep the default and accept it, or note that the best starting point lies inside a feasible region.
- MFU is only about 8%. The user may later want to see whether `flex_attention` can be made faster. Changing that means restarting all comparisons.
- The 27B LLM does not fit on 48 GB. Use Qwen3.5-0.8B (or 4B) locally for Centaur. For Karpathy Agent (Code), 0.8B is weak (worst row in the paper); an API model (Claude/Gemini) is the stronger option and frees the GPU of the LLM server.
- vLLM on this Blackwell card is unverified. Any OpenAI-compatible server works through `OPENAI_BASE_URL`.

### Remaining steps

1. Decide `CUDA_MEM_FRACTION` (the cap for the training subprocess) and use the same value for every method.
2. Check how the runner launches `train.py` (which interpreter) in `autoresearch_automl/core/`.
3. Smoke test the pipeline: `python -m autoresearch_automl.cli run --backend random --trials 2 --seed 0`.
4. Run 8-hour runs for cma_es, centaur and karpathy_agent, for seeds 0-2, one at a time (a single GPU cannot run them in parallel).
5. Compare best val_bpb, out-of-memory rate and incumbent traces between methods.

---

## UPDATE 2 — notebook, supervisor and speed investigation

**Deliverables (in `autoresearch-automl/`):** `centaur_experiment.ipynb` (pre-flight checks, detached launch, live dashboard, plots, stop) and `centaur_supervisor.py` (written by the notebook). The supervisor restarts the run with `--resume`, repairs a truncated `trials.jsonl`, pauses while vLLM is down. Tested with a fake trainer; not yet with a real trial. Training time is the sum of `training_seconds` over all saved trials, carried across restarts; an interrupted trial is discarded and re-run. Open caveat: CMA-ES's internal state is probably not restored on resume (replayed trials carry no CMA bookkeeping); unverified.

**Speed investigation (user asked for max GPU utilisation / faster training), measured on the RTX PRO 5000 Blackwell:**
- The printed "MFU ~8%" is relative to an H100's 989 TFLOPs and is misleading here.
- Achievable bf16 matmul on this card: ~191 TFLOPs (8192^3), ~161 TFLOPs for the model's own matmul shapes. Training reaches ~79 TFLOPs, i.e. about 41% of the matmul ceiling.
- The data loader is not a bottleneck (~4.2M tok/s available vs ~328K consumed).
- Profile (batch 32, 4 steps): matmuls (cutlass sm80 kernels) ~35% of GPU time, the flex_attention kernels ~12%, eager `aten::mul` ~9%; the rest is small kernels. Attention is not the main cost, so the attention patch is not what limits speed.
- Realistic software headroom is modest (order of 10-25%, not a multiple). Any change to `train.py` must be made BEFORE real runs and applied to every method, and the Karpathy Agent (Code) method edits train.py itself.
- Note: a faster `train.py` gives a better model per 300 s trial but NOT more trials, because the repo's budget counts training seconds, not wall time.
- No further speed change has been made. Decision pending with the user.

---

## UPDATE 3 — all-OOM first attempt, hardware-adapted search space (applies to EVERY method)

**What happened:** the first real Centaur attempt saved 34 trials, all out-of-memory (no trial trained), because the paper's DEVICE_BATCH_SIZE range (32-256) and default (128) do not fit a 48 GB GPU that also hosts vLLM. Results archived in `results/centaur_qwen3_5_0_8b/seed_0_archived_all_oom_*` (not deleted).

**Measured peak training VRAM (depth 8, vLLM running):** batch 16 = 9.8 GB, batch 32 = 19.0 GB, batch 64 = 37.4 GB. It scales ~0.6 GB per sample (activations, mainly the fp32 logits and their gradients over 2048 tokens x 8192 vocab), not the 50M parameters. With `CUDA_MEM_FRACTION=0.72` (~34 GB) batch 64 never fits; free VRAM next to vLLM (0.15) is ~36 GB, so 64 is infeasible regardless.

**Changes made (all must stay identical for CMA-ES, Centaur, Karpathy Agent, and any new method):**
- `autoresearch_automl/core/search_space.py`: DEVICE_BATCH_SIZE range 32-256 -> **8-32** (log); `KARPATHY_STARTING_CONFIG` DEVICE_BATCH_SIZE 128 -> **32**.
- `autoresearch/train.py`: default `DEVICE_BATCH_SIZE = 128` -> **32** (ConfigSpace default must lie inside the range; Karpathy Agent (Code) starts from this file).
- `README.md` table row updated.

**Why this is faithful in spirit:** DEVICE_BATCH_SIZE is the micro-batch; TOTAL_BATCH_SIZE (unchanged) fixes the effective batch via gradient accumulation, so it changes memory and speed, not the optimisation math. Trial 0 (baseline) now fits (~19 GB).

**Tests:** `tests/test_search_space.py`, `test_config_injector.py`, `test_real_train_py.py`, `test_centaur.py`: 32 pass, 2 fail. Both failures pre-exist (verified by stashing my change): `test_optuna_mapping_from_real` expects HEAD_DIM categorical, `test_fallback_on_llm_error` expects a CMA fallback that the backend deliberately no longer has.

## UPDATE 4 — Centaur seed 0 finished; CMA-ES run prepared; resume bug fixed (2026-12-02)

* **Centaur seed 0 finished**: 128 trials, 10.04 h training time (11.71 h wall), best val_bpb 1.0899 (trial 92) vs 1.1576 for trial 0.
  Trial 0 = Karpathy's starting config (not chosen by any algorithm; the runner always evaluates it first, then all methods start from it).
  The 0.8B LLM returned malformed JSON twice (trials 19, 23): the runner marked those trials failed and continued (no time lost).
* **Budget = training time only** (sum of `training_seconds`, 300 s/trial, 10 h => ~120 trained trials). LLM inference, compile and startup are NOT counted
  (repo/paper convention). Compare methods at equal training time and also at equal trial count.
* **Resume bug found and fixed**: the old `replay()` injected history as frozen trials, which carry none of Optuna's CMA-ES state, so every resume silently
  restarted CMA-ES from scratch (generation reset, sigma/covariance forgotten). New `backends/cma_resume.py::replay_via_ask_tell` replays history through
  ask/tell (baseline as frozen trial, like the live run), used by both `CmaESBackend.replay` and `CentaurBackend.replay`. Verified in
  `tests/test_cma_resume.py`: uninterrupted vs interrupted+resumed runs end with identical generation/sigma/mean (exact when configs are unsnapped; with
  power-of-2 snapping CMA-ES is told the recorded, snapped config). The finished Centaur seed 0 run never resumed, so it is unaffected.
* **Raw CMA-ES run**: `centaur_supervisor.py --backend cma_es` (no vLLM needed), notebook `cmaes_experiment.ipynb`, results in `results/cma_es/seed_0/`.
  Same train.py, search space, MEM_FRACTION 0.72, 300 s trials, 10 h training budget, seed 0.
* Pre-existing, unrelated test problems: `tests/test_resume.py` imports a missing `bohb_backend`; `test_optuna_mapping_from_real` and `test_fallback_on_llm_error` fail on the unmodified repo.
