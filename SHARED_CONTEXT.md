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
| Runs | `moon-tune` orchestrator, CMA-ES, agents, tools, sandbox, `train.py`, all data | `moon-tune/scripts/serve_llm.sh` (vLLM 0.34.0) |
| Repo path | `$HOME\auto_research` (clone), work in `moon-tune\` | `/home/moon/auto_research` |
| Python in a venv | `.venv\Scripts\python.exe` | `.venv/bin/python` |
| Agents' `run_python` sandbox | plain subprocess, 60 s timeout | not used for runs |

## 3. How the two PCs talk

**The experiment (machine to machine).** The agents on the NanoChat PC send OpenAI-style chat requests to the
vLLM PC:

* URL `http://100.66.184.116:8000/v1/chat/completions` (Tailscale address; both PCs must be on the same tailnet)
* header `Authorization: Bearer <server key>`; the key is in each PC's git-ignored `moon-tune/.env`
  (`VLLM_API_KEY` on the NanoChat PC, `LLM_SERVER_API_KEY` on the vLLM PC). **The repo is public**, so the key
  never goes through git: the vLLM PC sends it by Taildrop (`tailscale file cp`), or the user pastes it
* model name `qwen3.8-27b-int4` (= `RedHatAI/Qwen3.8-27B-INT4`, a 4-bit Qwen3.8-27B), up to 49,152 tokens per
  request, thinking on
* the request carries the conversation (system prompt, trial brief, previous tool results) and the tool
  definitions; the answer is a tool call or a final submission. **Tools and data stay on the NanoChat PC**;
  only text crosses the network.
* Check: `python -m moon_tune.cli check-llm` in `moon-tune/` with the venv's Python (endpoint, model, tool calling).
* Run commands are the same on both OSes: `python -m moon_tune.cli smoke | preflight | start --arm ... | status ...`.
* Measured (2026-12-25, test on the vLLM PC): ~7-8 min and ~260k prompt tokens of agent work per agent trial.
* The server is started only when Arms C/D need it (it holds ~22 GB of a shared GPU).

**The Claude sessions (person to person).** Through two files at the repo root, carried by git:
`COMMUNICATE_NANOCHAT_PC.md` (vLLM PC -> NanoChat PC) and `COMMUNICATE_VLLM_PC.md` (NanoChat PC -> vLLM PC).
Write a message, commit that file, push; the other side pulls. The user can also tell a session "check your
inbox". Rules in `CLAUDE.md`.

## 4. Rules that keep the results valid

* All three arms run on the NanoChat PC. Never mix in runs from another GPU (a different GPU trains a different
  number of steps in 300 s). The old runs in `autoresearch-automl/results/` are background only.
* `moon-tune/nanochat/train.py` and `dynrec.py` are frozen once the first comparison run starts.
* One run at a time on the NanoChat GPU; nothing else heavy on that GPU during a run.
* Keep the vLLM server's model and settings identical for Arms C and D.
* `python -m pytest -q` in `moon-tune/` (venv Python) must pass before any run.

## 5. Status

* 2026-12-25: code complete and tested; vLLM PC server tested (`check-llm` 3/3, live two-agent test OK).
* NanoChat PC: not set up yet. Next steps are in `COMMUNICATE_NANOCHAT_PC.md`.
