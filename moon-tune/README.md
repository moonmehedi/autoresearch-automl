# Moon-Tune

Hyperparameter optimisation for NanoChat (Karpathy's `autoresearch` GPT, 300 s per trial, minimise
`val_bpb`) where LLM agents **read the training dynamics** of every trial, not only its final score.

Hypothesis: an LLM cannot pick good hyperparameters from final scores alone; it has to see how the base model
learns during training (loss curves, gradient and update sizes per layer, dead units, attention entropy, ...).

Built on [autoresearch-automl](../autoresearch-automl) (sibling folder in this repo) (Ferreira et al., "Can LLMs Beat Classical
Hyperparameter Optimization Algorithms?", MIT licence) and its best method, Centaur (CMA-ES + LLM).

## The three arms (one code path, they differ only in who picks configs)

| Arm | `--arm` | Who picks the config |
|---|---|---|
| A | `cma_es` | CMA-ES on every trial (baseline, no LLM) |
| C | `agent_fixed` | CMA-ES, except every 3rd trial after the 10-trial warm-up: the Strategist **must** propose |
| D | `agent_decide` | after the warm-up the Strategist **decides on every trial**: CMA-ES's candidate or its own config |

In C and D the **Analyst** runs after every trial (from the warm-up's end). CMA-ES runs on every trial of
every arm and is always told the result of the config that was really trained.

## One trial

```
CMA-ES ask ──► Analyst (C, D): studies trials 0..n-1 in the live dataset with tools + own Python,
               updates notes/findings.md and notes/scratchpad.md, writes a summary
          ──► Strategist (C: every 3rd, D: every trial): reads brief + notes, checks evidence with tools,
               submit(decision = "cma" | "llm", config, reason)
          ──► train.py with the dynamics recorder (all arms) ──► CMA-ES tell
          ──► trials.jsonl ──► live dataset (Parquet + features) ──► notes snapshot
```

Agents: the **Analyst** and the **Strategist** are two LLM agents with the same toolset
(`moon_tune/agents/tools.py`): `get_run_overview`, `query_trials`, `get_trial_dynamics`, `compare_trials`,
`correlate`, `detect_anomalies`, `surrogate` (small gradient-boosting models), `get_cma_state`,
`read_notes`/`write_notes`, and `run_python` (their own pandas/scipy/sklearn code in a sandbox: read-only
filesystem, no network, 60 s). Each session starts a fresh conversation; the notes are their memory.

## What is recorded (every trial, every arm)

`nanochat/dynrec.py`, switched on by `MOONTUNE_DYN_DIR`; nothing is recorded inside the timed part of a
step, so it costs wall time, never training budget.

- every step: loss, smoothed loss, LR multiplier, Muon momentum, weight decay, step time, tokens/s,
  gradient norm (global and per parameter group)
- every 10 steps, per weight tensor: weight/gradient/update RMS and max, update/weight ratio,
  cosine(gradient, momentum); per-layer residual scalars
- every 50 steps on a fixed validation batch: probe loss, prediction entropy, top-1 accuracy, per layer
  residual RMS, attention/MLP output RMS, dead MLP units, attention entropy per head
- bf16 checkpoints at init, 25/50/75 % and the end (~100 MB each at depth 8), so anything else can be
  recomputed later

Run folder `data/runs/<arm>/seed_<N>/`: `trials.jsonl` (authoritative), `raw/` (what train.py wrote),
`live/` (`trials.parquet`/`.csv` one row per trial + `dynamics/trial_XXXX/*.parquet`,
`DATA_DICTIONARY.md`), `notes/` (+ `history/`), `agent_logs/` (every session in full), `orchestrator.log`.

## Setup

**Methodology (agents, data, arms, validity, for the paper):** [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

**Two PCs (current setup):** see [docs/TWO_PC_SETUP.md](docs/TWO_PC_SETUP.md). On the NanoChat PC,
`bash scripts/setup_trainer.sh` does everything below. Manual setup on one PC:

### Manual setup (one PC)

```bash
cd moon-tune
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
cp .env.example .env    # set the LLM provider and key; TRAIN_PYTHON = interpreter with torch
.venv/bin/python -m pytest -q                 # 12 tests, no GPU, no API calls
.venv/bin/python -m moon_tune.cli check-llm   # endpoint, model, tool calling
```

Training environment: `cd nanochat && uv sync` (torch 2.9.1, CUDA 12.8). Data and tokenizer:
`cd nanochat && .venv/bin/python prepare.py --num-shards 10` (into `~/.cache/autoresearch`).

## Running

```bash
bash scripts/preflight_trial.sh              # once, on a quiet machine: one recorded 300 s trial
bash scripts/start_run.sh cma_es 0 10        # Arm A, seed 0, 10 h training budget
bash scripts/start_run.sh agent_fixed 0 10   # Arm C
bash scripts/start_run.sh agent_decide 0 10  # Arm D
.venv/bin/python -m moon_tune.cli status data/runs/cma_es/seed_0
touch data/runs/cma_es/seed_0/STOP           # stop after the current trial; start again to resume
.venv/bin/python -m moon_tune.cli feasibility data/runs/cma_es/seed_0   # Stage 2, offline
```

One run at a time (each trial uses the whole GPU). Compare arms only under identical `train.py`, search
space, seed, budget, LLM and sampling settings. See `SHARED_CONTEXT.md` for decisions and status.
