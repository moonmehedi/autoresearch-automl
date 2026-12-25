# Shared context between the Claude sessions on PC-1 and PC-2

**Read this file before doing anything in this repo.** It records what the user is building, which
decisions were taken and why, and what is done. Two Claude sessions (one per PC) work on this project;
this file, carried by git, is how they stay in sync.

## How to use this file

* **Before you start:** `git pull`, then read this whole file.
* **When you or the user take a decision:** add it to the decision log (section 4), dated, with the PC
  and the reason. Never rewrite an old entry. If a decision is reversed, add a new entry that says so.
* **When you finish a piece of work:** update "Current status" (section 5).
* **Then commit and push** (only when the user says to), so the other PC sees it after `git pull`.
* Keep personal details (names, emails) out of this file. It is on GitHub.

---

## 1. Project in one paragraph

Hyperparameter optimisation (HPO) research on **NanoChat**: Karpathy's `autoresearch/train.py`, a
~50M-parameter GPT trained for 5 minutes per trial; the objective is `val_bpb` (lower is better). The
base code is the paper "Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on
autoresearch" (Ferreira et al., arXiv 2603.24647). Its best method, **Centaur**, is CMA-ES plus an LLM
that overrides CMA-ES on 30% of trials. **The user's hypothesis:** an LLM cannot pick good
hyperparameters from final scores alone. It must see the *training dynamics* (how the base model learns
during a trial) to judge whether the learner works. The user's method is called **Moon-Tune**. It is
compared against **plain CMA-ES**.

## 2. Hardware and roles

| Machine | GPU | Role |
|---|---|---|
| **PC-1** | NVIDIA RTX PRO 5000 Blackwell, 48 GB (sm_120) | Runs CMA-ES / Moon-Tune and **all NanoChat training**. Training may use the whole GPU. |
| **PC-2** | 32 GB | Runs **only the vLLM server**, which answers Moon-Tune's "next hyperparameters?" requests. |

They talk over the LAN: PC-1 calls `http://<PC2_IP>:8000/v1` (OpenAI-compatible API) with a shared
API key. Both PCs read the settings from `two_pc/two_pc.env` (git-ignored; template
`two_pc/two_pc.env.example`). How to start each side: `TWO_PC_SETUP.md`.

## 3. Branches

| Branch | Purpose |
|---|---|
| `main` | State before the two-PC split. Do not develop here. |
| `prompt-engineering` | **Direction 1 (current):** put training dynamics into the Moon-Tune prompt. |
| `Finetuning-LLM` | **Direction 2 (later):** fine-tune an LLM on recorded training dynamics. |

Both branches started from the same commit.

## 4. Decision log (append only, newest at the bottom)

**D1. Compare methods only with each other on this hardware, never with the paper's numbers.**
*Why:* the paper used an H200. This GPU is about 5x slower at this model, so a 5-minute trial buys far
less training (baseline val_bpb ≈ 1.16 here vs ≈ 0.99 in the paper). Same GPU + same budget for every
method keeps the comparison fair.

**D2. `train.py`: FlashAttention-3 replaced by PyTorch `flex_attention` with an equivalent causal
sliding-window mask. FROZEN.**
*Why:* FA3 has no kernel for sm_120 (Blackwell). The patch is mathematically equivalent. Any later change
to `train.py` changes speed, so all runs being compared must use the same file. The patched file is in
the `autoresearch/` submodule (which points to the paper author's repo and cannot be pushed). A copy is
kept in `experiments/own_gpu/train_patched.py`. **Only PC-1 needs it.**

**D3. Training budget = sum of `training_seconds` over trials (300 s each); 10 h per run.**
*Why:* repo/paper convention. LLM time, compile and startup are not counted, so LLM methods get no
penalty for thinking time. 10 h ≈ 120 trials; enough for CMA-ES in 14 dimensions.

**D4. CMA-ES resume fixed (`backends/cma_resume.py::replay_via_ask_tell`).**
*Why:* the original resume silently restarted CMA-ES from scratch. Verified by `tests/test_cma_resume.py`.

**D5. (2026-12-22) Split across two PCs: vLLM on PC-2, training on PC-1.**
*Why:* frees the training GPU entirely and gives the LLM its own GPU (room for a bigger model later).
Implemented in `two_pc/`, `centaur_supervisor.py` (`--api-key`, no HTTP proxy for the vLLM host).

**D6. (2026-12-22) Training uses the whole PC-1 GPU: `CUDA_MEM_FRACTION=1.0` (no cap).**
*Why:* the user asked for full-GPU training, and vLLM no longer shares the GPU. The old runs used 0.72.
Note: other users' desktop programs use about 8 GB of this GPU, so about 40 GB is really free.

**D7. (2026-12-22) Search space: `DEVICE_BATCH_SIZE` 8–32 → 8–64 (log). Default stays 32.**
*Why:* with the whole GPU free, batch 64 fits (measured peak 37.4 GB at depth 8); 128 does not.
DEVICE_BATCH_SIZE only changes memory/speed (gradient accumulation keeps TOTAL_BATCH_SIZE fixed).
Measured: batch 64 was *not* faster than 32 at depth 8 (≈328K vs ≈349K tok/s); the gain is that larger
models fit. The search space now differs from the old runs, see D9.

**D8. (2026-12-22) The proposed method is named Moon-Tune (backend `moon_tune`), compared against `cma_es`.**
*Why:* user's choice. Stage 0 (now): Moon-Tune = Centaur's loop (`MoonTuneBackend` subclasses
`CentaurBackend`) with a prompt naming the real GPU and its free memory, instead of the paper's
"H200, ~120GB". The training dynamics will go into the `{dynamics}` slot of `MOON_TUNE_PROMPT`.
The multi-agent framework is **postponed**; do not build it until the user asks.

**D9. (2026-12-22) New comparisons start fresh. The old single-PC runs are not the baseline.**
*Why:* D6 and D7 changed memory and search space. Re-run CMA-ES under the new setup and compare
Moon-Tune with that. Old results stay in `results/centaur_qwen3_5_0_8b/` and `results/cma_es/` for
reference only. New runs go to `results/moon_tune_<model>_twopc/seed_N/` and `results/cma_es_twopc/seed_N/`.

**D10. (2026-12-22) LLM for now: `Qwen/Qwen3.5-0.8B` with thinking disabled.**
*Why:* same model as the earlier Centaur run. A bigger model fits PC-2's 32 GB, but switching changes
the method; if it changes, all Moon-Tune runs being compared must use the same model.

**D11. (2026-12-23) Moon-Tune moves to its own repo `../moon-tune` (multi-agent version, user's request; ends the
postponement in D8).** Arms: A `cma_es`, C `agent_fixed`, D `agent_decide`, all with a training-dynamics recorder
in train.py. Decisions from here on are logged in `moon-tune/SHARED_CONTEXT.md` (M1...). This repo's runs and
results stay as they are.

**D12. (2026-12-25) The git repo is now rooted one level up, at `auto_research/`** (user's choice, branch
`prompt-engineering`). This project lives in `autoresearch-automl/`, Moon-Tune beside it in `moon-tune/`, so
Claude on either PC can read both. Root files: `README.md`, `SHARED_CONTEXT.md`, `CLAUDE.md`,
`COMMUNICATE_NANOCHAT_PC.md`, `COMMUNICATE_VLLM_PC.md`. Paths in this file are relative to `autoresearch-automl/`.
Branches `main` and `Finetuning-LLM` still have the old layout (files at the root): do not check them out in
the re-rooted folder. Moon-Tune's two-PC roles are the reverse of the old ones (training on the Windows PC,
vLLM on the Linux PC): see `../moon-tune/docs/TWO_PC_SETUP.md`. This folder's `TWO_PC_SETUP.md` and
`two_pc/` describe the old backends only.

## 5. Current status

* Done and tested: two-PC split (vLLM start, connection check, launcher); `moon_tune` backend and its
  live LLM call; full-GPU memory setting. Tests: 38 pass; 2 failures that predate this work
  (`test_fallback_on_llm_error`, `test_optuna_mapping_from_real`).
* Not done yet: no Moon-Tune or CMA-ES run under the new setup. No training-dynamics recording yet.
* Old results (single PC, 0.72 cap, batch 8–32), seed 0, 10 h: CMA-ES best 1.0862; Centaur-0.8B best
  1.0899.

## 6. Next steps (planned, not started)

1. Run `moon_tune` and `cma_es` (seed 0, 10 h each, one after the other) on the new setup.
2. Record NanoChat training dynamics in `train.py` (must be identical for both methods). Plan: per-step
   scalars logged *outside* the timed region (`train.py` only times t0→t1 of each step, so logging
   costs no budget), plus a few weight checkpoints per trial so anything else can be recomputed later.
   The sample format is `autoresearch_automl/backends/ann_training_dynamics_dataset.csv` (not in git, 52 MB).
3. Put a compact dynamics summary into the Moon-Tune prompt (`_format_dynamics`).
4. Later: multi-agent framework; fine-tuning (branch `Finetuning-LLM`).

## 7. Measured facts

**NanoChat training memory (fitted on 240 successful trials, max error 0.16 GB):**
`peak_GB ≈ 76.8·B·D·W/1e6 + 0.246·B + 0.174·D·W²/1e6 + 0.24`, where B = DEVICE_BATCH_SIZE,
D = DEPTH, W = model width = DEPTH·ASPECT_RATIO rounded up to a multiple of HEAD_DIM.
* Default config (depth 8, width 512): 5.1 / 9.6 / 18.5 / 36.5 GB at B = 8 / 16 / 32 / 64.
* Best configs found so far (depth 9–10, width 512, about 60M parameters): 5.8–10.9 GB.
* About 40% of the search space fits in 26–30 GB and 55% in 40 GB. The rest are large models that run
  out of memory on either card.
* The Centaur prompt is about 4.6K tokens (16K characters). Training dynamics will make it longer.
* Open (2026-12-22): the user is deciding which PC trains and which serves vLLM, because the new
  proposal may need a large LLM. Memory alone favours training on the 32 GB PC; **GPU speed decides**,
  since a 5-minute trial's result depends on throughput. Measure first.

## 8. Rules that must not be broken

* Moon-Tune and CMA-ES always run with the same `train.py`, search space, memory fraction, seeds and hours.
* One experiment at a time on PC-1 (each uses the whole GPU).
* Do not edit `train.py` once comparison runs have started.
* Never commit `two_pc/two_pc.env` (it holds the API key).
* Commit or push only when the user asks.
