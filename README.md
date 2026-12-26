# auto_research: LLM hyperparameter optimisation that reads training dynamics

**Research question.** Can an LLM choose better hyperparameters if it sees *how* the model trains (loss
curves, gradient and update sizes per layer, dead units, attention entropy, ...) instead of only each trial's
final score? Our hypothesis: yes; without the training dynamics an LLM cannot tell whether a configuration is
working or why it failed.

**Task.** NanoChat: Karpathy's `autoresearch` GPT (~50M parameters), trained for a fixed 300 s per trial;
the score is `val_bpb` (validation bits per byte, lower is better). 14 hyperparameters (learning rates, depth,
batch size, warm-up/warm-down, weight decay, attention window pattern, ...).

## The two projects in this repo

| Folder | What it is | Status |
|---|---|---|
| `autoresearch-automl/` | The base: reproduction of Ferreira et al., "Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on autoresearch". Its best method, **Centaur**, is CMA-ES plus an LLM that overrides CMA-ES on a fixed 30 % of trials, seeing only final scores. | Done: seed-0 runs of CMA-ES and Centaur on the Linux PC. Read it to understand the baseline. |
| `moon-tune/` | **Our method, Moon-Tune.** CMA-ES plus two LLM agents that read every trial's recorded training dynamics, keep notes, and decide when to override CMA-ES. | Built and tested; real runs not started. |

Other root files: `SHARED_CONTEXT.md` (facts both PCs share), `CLAUDE.md` (rules for Claude sessions),
`COMMUNICATE_NANOCHAT_PC.md` / `COMMUNICATE_VLLM_PC.md` (messages between the two PCs' Claude sessions),
`REPRODUCTION_DECISIONS.md` (early notes on the reproduction).

## Moon-Tune in one picture

```
for each trial n (300 s of training each, 10 h of training budget per run):
  CMA-ES proposes a candidate config
  Analyst agent   (after the warm-up, every trial): studies trials 0..n-1 in the LIVE DATASET
                  (raw dynamics + per-trial features) with analysis tools and its own Python (sandboxed),
                  updates notes/findings.md and notes/scratchpad.md, writes a short summary
  Strategist agent (Arm C: every 3rd trial, Arm D: every trial): reads the summary and notes, checks
                  evidence, and submits either "use CMA-ES's candidate" or its own config, with a reason
  train.py runs the chosen config with the dynamics RECORDER on (every arm)
  CMA-ES is told the result; the trial's dynamics are added to the live dataset
```

| Arm | Who picks the config |
|---|---|
| A `cma_es` | CMA-ES always (baseline; also produces the first dynamics dataset) |
| C `agent_fixed` | CMA-ES, but the Strategist must propose on every 3rd trial after a 10-trial warm-up |
| D `agent_decide` | after the warm-up the Strategist decides on every trial: CMA-ES or its own config |

Between A and C/D: an offline **feasibility check** on Arm A's data: can a small model (gradient boosting) or
the LLM predict which of two configs ends better from the first 30 % of their dynamics?

## Two PCs

```
 vLLM PC (Linux, RTX PRO 5000 48 GB, ~1 TB disk)             NanoChat PC (Windows, 32 GB GPU, ~100 GB disk)
 orchestrator, CMA-ES, Analyst + Strategist,  job queue (SSH: worker connects out)
 tools + sandbox, vLLM (Qwen3.8-27B 4-bit),  ◄─────────────────  worker-loop: next-job, train.py + recorder,
 ALL experiment data (live dataset, notes,   ◄─────────────────  then uploads dynamics, result, checkpoints;
 checkpoints)                                  results + data      deletes its copy (no admin rights needed)
```

Setup and run commands: `moon-tune/docs/TWO_PC_SETUP.md`. **Full methodology (for the paper): `moon-tune/docs/METHODOLOGY.md`**, figure in `moon-tune/docs/figures/`.
