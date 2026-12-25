# Two-PC setup: training on the Windows PC, the LLM on the Linux PC

```
 NANOCHAT PC  (Windows 11 + WSL2 Ubuntu, 32 GB GPU)              vLLM PC  (Linux, RTX PRO 5000 48 GB)
┌───────────────────────────────────────────────┐            ┌───────────────────────────────────┐
│ moon_tune.cli run  (inside WSL2)              │            │ vLLM (scripts/serve_llm.sh)       │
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

## Part 1. NanoChat PC (Windows): manual steps, once

These need a person at the Windows PC (admin rights). About 30 minutes plus downloads.

**1.1 NVIDIA driver.** Install the latest NVIDIA driver for Windows. Do **not** install a driver inside
WSL. Check in PowerShell: `nvidia-smi` shows the GPU.

**1.2 WSL2 with Ubuntu.** In PowerShell **as administrator**:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart Windows when asked. Open "Ubuntu" from the Start menu and create a Linux user name and password.
Then, in PowerShell: `wsl --update`.

**1.3 WSL settings.** Create the file `C:\Users\<you>\.wslconfig` with:

```ini
[wsl2]
# WSL gets half the RAM by default; the data loader needs more. Use about 3/4 of the PC's RAM.
memory=48GB
swap=16GB
# Never shut the Linux VM down while idle (it would kill a running experiment).
vmIdleTimeout=-1
# Windows 11 22H2 or newer: WSL shares Windows' network, so it sees Tailscale directly.
networkingMode=mirrored
```

Adjust `memory` to the PC (e.g. 48GB on a 64 GB PC). Then in PowerShell: `wsl --shutdown`, and open Ubuntu again.

**1.4 Tailscale.** Install Tailscale for Windows (tailscale.com/download), sign in to the **same tailnet
as the vLLM PC**. Check in Ubuntu:

```bash
ping -c 2 100.66.184.116
```

If that fails with `networkingMode=mirrored`, install Tailscale inside Ubuntu too:
`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up`.

**1.5 Keep the PC awake and stop forced restarts during runs.** A run takes ~12 h per arm (~1.5 days for
A, C and D).
* Settings > System > Power: Screen and sleep "Never" when plugged in.
* Settings > Windows Update: "Pause updates" for 2-3 weeks. A Windows restart kills a run; it resumes
  from the last finished trial once started again, but no one restarts it automatically.

**1.6 Get the code** (in Ubuntu, in the Linux home folder, **not** under `/mnt/c`):

```bash
sudo apt update && sudo apt install -y gh git
gh auth login                      # GitHub.com, HTTPS, log in with the browser
gh repo clone moonmehedi/autoresearch-automl ~/auto_research -- -b prompt-engineering
cd ~/auto_research/moon-tune       # run everything from here
```

**1.7 Setup script** (installs everything else, downloads ~1 GB of data, runs the tests and a 20 s GPU
training check):

```bash
bash scripts/setup_trainer.sh
```

**1.8 The LLM key.** Put the vLLM PC's key into `~/auto_research/moon-tune/.env` (line `VLLM_API_KEY=`). Get it from the
vLLM PC's user by a private message (it is `LLM_SERVER_API_KEY` in the vLLM PC's `.env`). **Never put it in
git, SHARED_CONTEXT.md or any other tracked file.**

**1.9 Optional: Claude Code on the NanoChat PC** (in Ubuntu), so a Claude session there can run and
watch the experiment: install it from the Claude Code docs, start it in `~/auto_research` (the repo root). It reads
`CLAUDE.md` and `SHARED_CONTEXT.md` first, which tell it what to do.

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

## Part 3. Running (on the NanoChat PC, in Ubuntu)

```bash
cd ~/auto_research/moon-tune
bash scripts/preflight_trial.sh                # once: one recorded 300 s trial; check the numbers
bash scripts/start_run.sh cma_es 0 10          # Arm A (no LLM needed), ~12 h
.venv/bin/python -m moon_tune.cli status data/runs/cma_es/seed_0
.venv/bin/python -m moon_tune.cli feasibility data/runs/cma_es/seed_0     # after A: Stage 2, offline

.venv/bin/python -m moon_tune.cli check-llm    # vLLM PC reachable? model there? tool calls work?
bash scripts/start_run.sh agent_fixed 0 10     # Arm C
bash scripts/start_run.sh agent_decide 0 10    # Arm D
```

One run at a time (the start script refuses a second). Stop with `touch data/runs/<arm>/seed_0/STOP`;
start the same command again to resume. If the vLLM PC is unreachable during C or D, the agents' requests
retry with back-off; a trial whose Strategist fails is trained with CMA-ES's config and marked
`cma_fallback` in `trials.jsonl`, so check how many there are before comparing the arms.

---

## Part 4. How the Claude sessions on the two PCs talk to each other

See the repo root: `CLAUDE.md` (rules, who may edit what), `COMMUNICATE_NANOCHAT_PC.md` (instructions and replies
for the NanoChat PC) and `COMMUNICATE_VLLM_PC.md` (reports from the NanoChat PC to the vLLM PC).
