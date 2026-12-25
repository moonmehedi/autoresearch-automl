# Two-PC setup: training on the NanoChat PC (Windows), the LLM on the vLLM PC (Linux)

```
 NANOCHAT PC  (native Windows, 32 GB GPU)                         vLLM PC  (Linux, RTX PRO 5000 48 GB)
┌───────────────────────────────────────────────┐            ┌───────────────────────────────────┐
│ moon_tune.cli run  (PowerShell, native)       │            │ vLLM (scripts/serve_llm.sh)       │
│  ├─ CMA-ES                                    │  HTTP+key  │  RedHatAI/Qwen3.8-27B-INT4        │
│  ├─ Analyst + Strategist agents ──────────────┼──────────► │  served as "qwen3.8-27b-int4"     │
│  │   (tools + sandbox run here, on the data)  │ ◄──────────┼  OpenAI-compatible API, port 8000 │
│  ├─ train.py + recorder (whole GPU)           │  Tailscale │  listens on its Tailscale IP only │
│  └─ data/runs/... (all results, live dataset) │            │  needs an API key                 │
└───────────────────────────────────────────────┘            └───────────────────────────────────┘
```

* Everything except the LLM runs on the **NanoChat PC**: CMA-ES, the agents, their tools and sandbox,
  training and all data. Only the agents' chat requests cross the network (text, a few kB each).
* Arm A (CMA-ES) does not use the vLLM PC at all. Start it as soon as the NanoChat PC is set up.
* The two PCs talk over **Tailscale**. The vLLM PC is `100.66.184.116` on the lab's tailnet.
* **All three arms must run on the NanoChat PC.** Do not compare them with runs from another GPU: a
  different GPU trains a different number of steps in 300 s.

---

## Part 1. NanoChat PC (native Windows)

Needed on the PC (the user installs these): NVIDIA driver, Git for Windows, VS Code with the Claude extension,
Tailscale signed in to the same tailnet as the vLLM PC, and ~200 GB free disk to start (~500 GB for all three
arms, mostly weight checkpoints). The PC must not sleep or restart during a run (power settings, pause Windows
Update). No WSL, no Ubuntu.

Everything else (uv, both Python environments, torch + triton-windows, data, tests, the 20 s NanoChat test,
the preflight) is done by the NanoChat PC's Claude, step by step, from tasks T1-T5 in
`../../COMMUNICATE_NANOCHAT_PC.md` (repo root). In short, in PowerShell:

```powershell
git clone -b prompt-engineering https://github.com/moonmehedi/autoresearch-automl.git $HOME\auto_research
cd $HOME\auto_research\moon-tune
setx PYTHONUTF8 1; $env:PYTHONUTF8 = "1"
uv venv --python 3.12 .venv; uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
cd nanochat; uv sync --python 3.12; .venv\Scripts\python.exe prepare.py --num-shards 10; cd ..
Copy-Item .env.example .env            # then VLLM_API_KEY=<key> (sent privately, never via git: the repo is public)
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m moon_tune.cli smoke       # 20 s of NanoChat training on the GPU
```

On Linux (or WSL) instead: `bash scripts/setup_trainer.sh` does the same.

---

## Part 2. vLLM PC (Linux): already prepared

Done on this PC: vLLM 0.34.0 in `~/vllm-env`, the model `RedHatAI/Qwen3.8-27B-INT4` downloaded, server
settings and a fresh API key in `.env` (`LLM_SERVER_*`).

**Memory.** This 48 GB GPU is shared: other users' desktops and jobs already use about 24 GB, so vLLM is
set to take 46 % (≈ 22 GB): the 4-bit model (~19 GB) plus a 49k-token cache. `serve_llm.sh` checks the
free memory first and stops with a message if there is not enough.

Start it before Arms C/D, keep it running until both are done:

```bash
cd ~/auto_research/moon-tune
tmux new -s llm 'bash scripts/serve_llm.sh'     # leave tmux: Ctrl+b then d;  back: tmux attach -t llm
```

---

## Part 3. Running (on the NanoChat PC)

Same commands on Windows and Linux; `python` = the venv's interpreter (`.venv\Scripts\python.exe` on Windows,
`.venv/bin/python` on Linux), run from `moon-tune/`:

```
python -m moon_tune.cli preflight                       # once: one recorded 300 s trial; check the numbers
python -m moon_tune.cli start --arm cma_es --seed 0 --hours 10        # Arm A (no LLM needed), ~12 h
python -m moon_tune.cli status data/runs/cma_es/seed_0
python -m moon_tune.cli feasibility data/runs/cma_es/seed_0           # after A: Stage 2, offline
python -m moon_tune.cli check-llm                       # vLLM PC reachable? model there? tool calls work?
python -m moon_tune.cli start --arm agent_fixed --seed 0 --hours 10   # Arm C
python -m moon_tune.cli start --arm agent_decide --seed 0 --hours 10  # Arm D
```

`start` runs in the foreground (keep the terminal open) and restarts the run after a crash; it refuses to
start while another run is active. Stop cleanly by creating the file `data/runs/<arm>/seed_0/STOP` (the current
trial finishes first); the same `start` command resumes. If the vLLM PC is unreachable during C or D, requests
are retried with back-off; a trial whose Strategist fails is trained with CMA-ES's config and marked
`cma_fallback` in `trials.jsonl`, so check how many there are before comparing the arms.

---

## Part 4. How the Claude sessions on the two PCs talk to each other

See the repo root: `CLAUDE.md` (rules, who may edit what), `COMMUNICATE_NANOCHAT_PC.md` (instructions and replies
for the NanoChat PC) and `COMMUNICATE_VLLM_PC.md` (reports from the NanoChat PC to the vLLM PC).
