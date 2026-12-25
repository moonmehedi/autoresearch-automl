# Two-PC setup: the experiment on the vLLM PC, training on the NanoChat PC

```
 vLLM PC (Linux, RTX PRO 5000 48 GB, ~1 TB disk)              NanoChat PC (native Windows, 32 GB GPU, ~100 GB)
 python -m moon_tune.cli start ...                SSH
  ├─ CMA-ES                                     ───────────►  worker (python -m moon_tune.cli worker-*)
  ├─ Analyst + Strategist (tools, sandbox)      ◄───────────   train.py + recorder, one trial at a time
  ├─ vLLM: Qwen3.8-27B 4-bit (scripts/serve_llm)  Tailscale    result line, dynamics, checkpoints,
  └─ data/runs/...  (ALL data, live dataset)                   then deletes the trial folder
```

* The **vLLM PC** runs the experiment and keeps all data; the **NanoChat PC** only trains
  (`moon_tune/core/remote.py`). Its disk holds the environments, the data cache and at most ~2 trials.
* Per trial: `worker-trial` (config on stdin, one result line back), `worker-fetch --part dynamics` (now, a
  few MB), `worker-fetch --part checkpoints` + `worker-clean` (background, during the next trial).
* Training timings come from the NanoChat PC, so transfers never count against the training budget.
* Both PCs must be on the same git commit (the worker checks `train.py`, `dynrec.py`, `prepare.py`).
* All three arms train on the NanoChat PC's GPU; never compare with runs from another GPU.

---

## Part 1. NanoChat PC (Windows): once

The user installs: NVIDIA driver, Git for Windows, VS Code with the Claude extension, Tailscale (same tailnet as
the vLLM PC). Power: never sleep; pause Windows Update during runs.

The NanoChat PC's Claude then does tasks T1-T4 of `../../COMMUNICATE_NANOCHAT_PC.md`: clone the repo, create
both environments (`uv`), download the data, run the tests and the 20 s `smoke` training test, and enable
Windows' OpenSSH server with the vLLM PC's public key. No `.env` is needed there.

## Part 2. vLLM PC (Linux): once

Already done: vLLM 0.34.0 in `~/vllm-env`, model `RedHatAI/Qwen3.8-27B-INT4`, `scripts/serve_llm.sh`, server key
in `.env`, SSH key `~/.ssh/moontune_nanochat`.

After the NanoChat PC reports T4, in `moon-tune/.env`:
```
TRAINER=remote
REMOTE_HOST=<windows-user>@<tailscale-ip>
REMOTE_PYTHON=C:\Users\<windows-user>\auto_research\moon-tune\.venv\Scripts\python.exe
REMOTE_SSH_OPTS=-i /home/moon/.ssh/moontune_nanochat
```
Then `.venv/bin/python -m moon_tune.cli check-worker` (reachable, same code, GPU, disk).

LLM server (only for Arms C/D; it holds ~22 GB of this shared GPU, so stop it afterwards):
```bash
tmux new -s llm 'bash scripts/serve_llm.sh'      # leave: Ctrl+b d; back: tmux attach -t llm
```

## Part 3. Running (on the vLLM PC, in `moon-tune/`, inside tmux)

```bash
.venv/bin/python -m moon_tune.cli preflight                        # one recorded 300 s trial on the NanoChat GPU
.venv/bin/python -m moon_tune.cli start --arm cma_es --seed 0 --hours 10        # Arm A, ~12 h
.venv/bin/python -m moon_tune.cli status data/runs/cma_es/seed_0
.venv/bin/python -m moon_tune.cli feasibility data/runs/cma_es/seed_0           # after A, offline
.venv/bin/python -m moon_tune.cli check-llm
.venv/bin/python -m moon_tune.cli start --arm agent_fixed --seed 0 --hours 10   # Arm C
.venv/bin/python -m moon_tune.cli start --arm agent_decide --seed 0 --hours 10  # Arm D
```

`start` restarts the run after a crash or while the NanoChat PC is unreachable (it resumes from the last
finished trial) and refuses a second run. Stop cleanly: `touch data/runs/<arm>/seed_0/STOP`.
A trial whose Strategist fails uses CMA-ES's config and is marked `cma_fallback`.

Single-PC use still works: `TRAINER=local` trains on the same PC (Linux: `bash scripts/setup_trainer.sh`).

## Part 4. How the Claude sessions talk

Repo root: `CLAUDE.md` (rules, who may edit what), `COMMUNICATE_NANOCHAT_PC.md` (vLLM PC -> NanoChat PC),
`COMMUNICATE_VLLM_PC.md` (NanoChat PC -> vLLM PC). Once SSH works, the vLLM PC's Claude can also run commands on
the NanoChat PC directly.
