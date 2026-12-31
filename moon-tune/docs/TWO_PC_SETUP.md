# Two-PC setup: the experiment on the vLLM PC, training on the NanoChat PC

```
 vLLM PC (Linux, RTX PRO 5000 48 GB, ~1 TB disk)              NanoChat PC (native Windows, RTX 5090 32 GB, no admin)
 python -m moon_tune.cli start ...          SSH: the worker connects OUT
  ├─ CMA-ES                                   ◄───────────  python -m moon_tune.cli worker-loop
  ├─ Analyst + Strategist (tools, sandbox)    next-job ──►   train.py + recorder, one trial at a time
  ├─ vLLM: Qwen3.8-27B 4-bit (serve_llm.sh)   ◄───────────   put-files dynamics, put-result,
  ├─ data/queue/  (pending, claimed, results)                put-files checkpoints, finish,
  └─ data/runs/... (ALL data, live dataset)                  then deletes the trial folder
```

* The **vLLM PC** runs the experiment and keeps all data; the **NanoChat PC** only trains
  (`moon_tune/core/jobqueue.py`, `TRAINER=queue`). Its disk holds the environments, the data cache and one trial.
* The worker's key may run only `cli queue-gate` on the vLLM PC (forced command in `~/.ssh/authorized_keys`).
* Training timings come from the NanoChat PC, so transfers never count against the training budget.
* Both PCs must be on the same git commit (the worker checks `train.py`, `dynrec.py`, `prepare.py`).
* All three arms train on the NanoChat PC's GPU; never compare with runs from another GPU.

---

## Part 1. NanoChat PC (Windows, no admin rights): once

Installed already: NVIDIA driver, Git for Windows, VS Code with the Claude extension. Power: never sleep; no
restarts during runs. The NanoChat PC's Claude does tasks T1-T5 of `../../COMMUNICATE_NANOCHAT_PC.md`: clone,
both environments (`uv`), data, tests, the 20 s `smoke` test; a worker SSH key and `moon-tune\.env`
(`QUEUE_HOST`, `QUEUE_SSH_OPTS`); then, once its key is added here, `cli worker-loop` in its own window.

## Part 2. vLLM PC (Linux): once

Already done: vLLM 0.34.0 in `~/vllm-env`, model `Qwen/Qwen3.8-27B-FP8` (M18), `scripts/serve_llm.sh`, server key
in `.env`.

When the NanoChat PC reports its public key, add one line to `~/.ssh/authorized_keys`:
```
from="<its IP>",restrict,command="/home/moon/auto_research/moon-tune/.venv/bin/python -X utf8 -m moon_tune.cli queue-gate" ssh-ed25519 AAAA... moontune-worker
```
and set `TRAINER=queue` in `moon-tune/.env`. Once its worker runs: `.venv/bin/python -m moon_tune.cli check-worker`
(last seen, GPU, same code), then `cli preflight` (one real 300 s trial through the queue).

LLM server (only for Arms C/D; it holds ~34 GB of this shared GPU). It starts and stops by itself (M24):
`cli start` for Arm C/D starts it, and it is stopped when the run ends or after 10 idle minutes. By hand:
```bash
.venv/bin/python -m moon_tune.cli llm up       # or: llm down | llm status   (log: data/logs/llm_server.log)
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
