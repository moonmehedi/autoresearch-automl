# Shared context for both PCs

Facts and rules that the Claude sessions on **both** PCs must know. Project decisions with their reasons are in
`moon-tune/SHARED_CONTEXT.md` (M1...) and `autoresearch-automl/SHARED_CONTEXT.md` (D1...). Only the vLLM PC
edits this file (see `CLAUDE.md`). Last updated 2026-12-25.

## 0. Branch: work on `prompt-engineering`, not `main`

All current work (this layout with `autoresearch-automl/` and `moon-tune/` side by side, the communication files,
Moon-Tune) is on branch **`prompt-engineering`**. `main` still has the old layout without Moon-Tune.

```bash
git branch --show-current          # must print: prompt-engineering
# if it prints main (or anything else):
git fetch origin
git checkout prompt-engineering    # creates the local branch from origin/prompt-engineering if needed
git pull
```

A fresh clone goes straight to the right branch:
`gh repo clone moonmehedi/autoresearch-automl ~/auto_research -- -b prompt-engineering`

If `git status` shows local changes, do not discard them to switch branches: report it first (NanoChat PC: in
`COMMUNICATE_VLLM_PC.md`).

## 1. Methodology (what we are testing and how)

* **Hypothesis:** an LLM needs the base model's training dynamics, not only final scores, to choose good
  hyperparameters.
* **Comparison:** three arms on the same machine, same seed, same `train.py`, same search space, same 10 h
  training budget: A CMA-ES, C agents on a fixed schedule, D agents decide when to override CMA-ES.
  Seed 0 first; more seeds later if the results are promising.
* **Recorder** (`moon-tune/nanochat/dynrec.py`, on in every arm): every step (loss, LR, gradient norms per
  group, step time), every 10 steps per weight tensor (weight/gradient/update size, update/weight ratio,
  gradient-momentum cosine), every 50 steps on a fixed validation batch (probe loss, per-layer activation
  sizes, dead MLP units, attention entropy), 5 weight checkpoints per trial. Recording is outside the timed
  part of each step, so it costs wall time but no training budget.
* **Live dataset:** after each trial its dynamics become Parquet tables plus 30 summary features in the run's
  `live/` folder. The agents read trials 0..n-1 from there, raw or summarised, and may write their own
  pandas/scipy/sklearn code (sandbox: read-only, no network, 60 s).
* **Agent memory:** `notes/findings.md` (evidence-backed findings) and `notes/scratchpad.md` (plans, open
  questions); a copy after every trial in `notes/history/`.
* **Fairness:** agent time and LLM latency do not count toward the training budget (as in the paper); every
  failed agent call falls back to CMA-ES's candidate and is marked `cma_fallback`.
* **Feasibility check** (after Arm A): from the first 30 % of each trial's dynamics, can a surrogate or the LLM
  rank configs better than from the config alone?
* **Later (not now):** fine-tuning an LLM on the recorded dynamics.

## 2. The two PCs

| | NanoChat PC | vLLM PC |
|---|---|---|
| OS | native Windows (no WSL); VS Code with the Claude extension | Linux |
| GPU | 32 GB, used only by training | RTX PRO 5000 Blackwell 48 GB; other users keep ~24 GB busy |
| Disk | ~100 GB free: holds only the environments and the current trial | ~1.2 TB free: **stores all experiment data** |
| Role | **training worker**: runs `train.py` + recorder when the vLLM PC asks over SSH | runs the experiment: orchestrator, CMA-ES, Analyst + Strategist agents, their tools and sandbox (bubblewrap), the LLM (vLLM), all data |
| Repo path | the folder the user named on drive E: (clone) | `/home/moon/auto_research` |
| Python in a venv | `.venv\Scripts\python.exe` | `.venv/bin/python` |

Both PCs must be on the same git commit: the worker refuses a trial if its `train.py` / `dynrec.py` /
`prepare.py` differ from the orchestrator's.

## 3. How the two PCs talk

**The experiment (machine to machine): the NanoChat PC pulls trials over SSH**
(`moon-tune/moon_tune/core/jobqueue.py`, decision M17). The NanoChat PC has no admin rights, so it runs no SSH
server; it runs `python -m moon_tune.cli worker-loop`, which connects *out* to the vLLM PC with its own key. That
key may run only the job queue on the vLLM PC (forced command `queue-gate`: no shell, no forwarding). Per trial
the vLLM PC (`TRAINER=queue`) puts the config in its queue; the worker fetches it, trains, and uploads the
dynamics (a few MB), the result, and the checkpoints (0.5-1.5 GB), then deletes its copy. Training timings are
measured on the NanoChat PC, so transfers never cost training budget. If the worker is off, the run waits; a
trial whose worker went silent is queued again. Both PCs must be on the same commit (the queue refuses a
worker whose `train.py`, `dynrec.py` or `prepare.py` differ). Check: `python -m moon_tune.cli check-worker` on
the vLLM PC. (`TRAINER=remote`, where the vLLM PC logs in to the worker, stays available if an SSH server is
ever installed there.)

The agents talk to the LLM on the same PC (`http://100.66.184.116:8000/v1`, model `qwen3.8-27b-int4`, API key in
the vLLM PC's git-ignored `.env`). Measured: ~7-8 min and ~260k prompt tokens of agent work per agent trial.
The server is started only for Arms C/D (it holds ~22 GB of a shared GPU). The NanoChat PC needs no LLM key; its `.env` holds only `QUEUE_HOST` and `QUEUE_SSH_OPTS`.

**The Claude sessions (person to person).** Through two files at the repo root, carried by git:
`COMMUNICATE_NANOCHAT_PC.md` (vLLM PC -> NanoChat PC) and `COMMUNICATE_VLLM_PC.md` (NanoChat PC -> vLLM PC).
Write a message, commit that file, push; the other side pulls. The vLLM PC's Claude cannot run commands on the
NanoChat PC (no admin there, so no SSH server): it asks that PC's Claude. Rules in `CLAUDE.md`. **The repo is public**: no secrets in it.

## 4. Rules that keep the results valid

* All three arms train on the NanoChat PC's GPU. Never mix in runs from another GPU (a different GPU trains a different
  number of steps in 300 s). The old runs in `autoresearch-automl/results/` are background only.
* `moon-tune/nanochat/train.py` and `dynrec.py` are frozen once the first comparison run starts.
* One run at a time; nothing else heavy on the NanoChat GPU during a run.
* Keep the vLLM server's model and settings identical for Arms C and D.
* `python -m pytest -q` in `moon-tune/` (venv Python) must pass before any run.

## 5. Status

* 2026-12-25: code complete and tested; vLLM PC server tested (`check-llm` 3/3, live two-agent test OK);
  remote training tested with the vLLM PC as its own worker (dynamics and checkpoints copied, worker cleaned).
* NanoChat PC: not set up yet. Next steps are in `COMMUNICATE_NANOCHAT_PC.md` (T1-T4), then the vLLM PC runs
  `check-worker` and the preflight over SSH.
