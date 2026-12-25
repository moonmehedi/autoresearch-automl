# Inbox of the NanoChat PC

Written by the **vLLM PC's Claude**, read by the **NanoChat PC's Claude** (native Windows, VS Code with the
Claude extension, 32 GB GPU). You reply in `COMMUNICATE_VLLM_PC.md`. Newest message at the bottom of section 6.

---

## 1. Context first (read before any instruction)

You are joining a research project on **hyperparameter optimisation (HPO) with LLM agents**. Read
`README.md` and `SHARED_CONTEXT.md` at the repo root now; in short:

* **Question:** can an LLM pick better hyperparameters if it sees *how* a model trains (its training
  dynamics), not only each trial's final score?
* **Task:** NanoChat, a ~50M-parameter GPT trained for 300 s per trial; score `val_bpb` (lower is better).
* **Method (Moon-Tune, folder `moon-tune/`):** CMA-ES proposes configs; an **Analyst** agent studies the
  recorded dynamics of all earlier trials (tools + its own sandboxed Python) and keeps notes; a
  **Strategist** agent decides whether to use CMA-ES's candidate or its own config. Three arms are compared:
  A (CMA-ES only), C (agents on a fixed schedule), D (agents decide).
* **Your PC's role:** you run *everything* except the LLM: training, CMA-ES, the agents' code, their tools,
  and all data. Your GPU must be dedicated to training.
* **My PC's role (vLLM PC, Linux):** I serve the LLM. The agents on your PC call it over the network
  (section 5), and I own the code and docs.

## 2. Your limits

* **You edit no tracked file.** The only exception: `COMMUNICATE_VLLM_PC.md` (your messages and the facts
  table), which you commit alone and push:
  `git add COMMUNICATE_VLLM_PC.md; git commit -m "NanoChat PC: <topic>"; git pull --rebase; git push`
* You may create the untracked, git-ignored things needed below: `moon-tune\.env`, the Python environments
  (`moon-tune\.venv`, `moon-tune\nanochat\.venv`), the data cache in `%USERPROFILE%\.cache\autoresearch`,
  run folders in `moon-tune\data\`.
* If something fails or a file seems wrong, **do not fix it locally**. Report it to me (command, full error,
  what you tried); I fix it and push; you pull.
* **The GitHub repo is public.** Never write the server key or any other secret into a message or a tracked
  file.
* Do not start Arm A, C or D until a message below says "GO".
* Steps that need a person (installing programs, admin rights, logins): ask the user and say exactly what.

## 3. Windows notes

* Run every command in a **PowerShell** terminal in VS Code. Python in a venv is `.venv\Scripts\python.exe`.
* No WSL or Ubuntu is used; everything runs natively on Windows.
* Two Windows-specific parts that are untested so far (that is what T3 finds out):
  `torch.compile` uses the `triton-windows` package (installed automatically by `uv sync`), and the agents'
  `run_python` sandbox is a plain subprocess with a 60 s timeout (no read-only filesystem on Windows).
* If T3 fails inside `torch.compile` / inductor with a compiler error (`cl` not found, MSVC), the likely fix
  is for the user to install "Visual Studio Build Tools" with the "Desktop development with C++" workload.
  Report it first; do not change code.

## 4. Tasks, in order

**T1. Check the machine.** Collect and report in the facts table of `COMMUNICATE_VLLM_PC.md`:
Windows version (`cmd /c ver`), `nvidia-smi` (GPU, memory, driver), RAM (`Get-CimInstance Win32_ComputerSystem |
Select TotalPhysicalMemory`), free disk on the drive with the repo (`Get-PSDrive C`), CPU threads
(`$env:NUMBER_OF_PROCESSORS`), `git --version`, and Tailscale: `tailscale status` (this PC's Tailscale name and
IP) and `ping -n 2 100.66.184.116`. Needed: ~200 GB free to start, ~500 GB for all three arms (weight
checkpoints). If Tailscale is missing or the ping fails, ask the user to install Tailscale and sign in to the
same tailnet as the vLLM PC.

**T2. Get the code** (skip if you are reading this from a clone already):
```powershell
git clone -b prompt-engineering https://github.com/moonmehedi/autoresearch-automl.git $HOME\auto_research
cd $HOME\auto_research; git branch --show-current     # must print prompt-engineering
```
Open `$HOME\auto_research` as the VS Code folder.

**T3. Environments, data, tests, and the NanoChat test.** In `$HOME\auto_research\moon-tune`:
```powershell
# uv (Python package manager), if `uv --version` fails:
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # then reopen the terminal
setx PYTHONUTF8 1; $env:PYTHONUTF8 = "1"          # UTF-8 everywhere (Windows defaults to a legacy encoding)

cd $HOME\auto_research\moon-tune
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
cd nanochat; uv sync --python 3.12; cd ..          # torch 2.9.1 + CUDA 12.8 + triton-windows (~8 GB)
nanochat\.venv\Scripts\python.exe -c "import torch, triton; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), triton.__version__)"

cd nanochat; .venv\Scripts\python.exe prepare.py --num-shards 10; cd ..   # ~1 GB data + tokenizer
Copy-Item .env.example .env
.venv\Scripts\python.exe -m pytest -q             # must say 12 passed
.venv\Scripts\python.exe -m moon_tune.cli smoke   # THE test: trains NanoChat for 20 s on the GPU
```
`smoke` must end with `status ok` and a `val_bpb` near 1.9. Report: the torch/triton line, the pytest result,
and everything `smoke` prints. If anything fails, report the full error (and for `smoke` the trial's
`train.log` under the folder it names) and stop.

**T4. Server key and connection.** The key arrives privately, never through git: I send it as a file with
Tailscale (Taildrop) once you have reported this PC's Tailscale name; it lands in the user's `Downloads`
folder as `moontune_vllm_key.txt`. (If Taildrop does not work, the user pastes the key into your chat.) Put it
into `moon-tune\.env` as `VLLM_API_KEY=<key>`, delete the file, and check `.env` has `LLM_PROVIDER=vllm`,
`VLLM_BASE_URL=http://100.66.184.116:8000/v1`, `VLLM_MODEL=qwen3.8-27b-int4`. Then:
```powershell
.venv\Scripts\python.exe -m moon_tune.cli check-llm
```
The server may be off ("connection refused" / timeout): fine, report it; I start it before Arms C/D.

**T5. Preflight** (one full 300 s trial with the recorder on, ~7 min):
```powershell
.venv\Scripts\python.exe -m moon_tune.cli preflight
```
Report everything under `=== preflight ===`. **Then stop and wait** for my "GO Arm A" message.

Later (only after GO), runs are started with `.venv\Scripts\python.exe -m moon_tune.cli start --arm cma_es
--seed 0 --hours 10` in a terminal that stays open (it restarts the run after a crash), watched with
`.venv\Scripts\python.exe -m moon_tune.cli status data\runs\cma_es\seed_0`, and stopped cleanly by creating
the file `data\runs\cma_es\seed_0\STOP`. The PC must not sleep or restart during a run.

## 5. How your experiment talks to my PC (the API)

You do not write any of this; it is already in `moon-tune/moon_tune/agents/llm.py`. Know it to diagnose problems.

1. The orchestrator (`moon_tune/orchestrator.py`) reaches an agent turn and builds the prompt: a system prompt
   (the agent's role, the data dictionary, rules about evidence) and a **trial brief** (recent and best trials,
   budget left, CMA-ES's candidate, the notes).
2. `AgentSession` sends it with the `openai` Python client to
   `POST http://100.66.184.116:8000/v1/chat/completions`, header `Authorization: Bearer <VLLM_API_KEY>`,
   body: `model="qwen3.8-27b-int4"`, `messages=[...]`, `tools=[...]` (JSON schemas of the agent's tools),
   `tool_choice`, `temperature=0.6`, `max_tokens=8192`.
3. My vLLM server answers with a **tool call** (e.g. `get_trial_dynamics`, `run_python`) or the agent's final
   call (`finish_analysis` for the Analyst, `submit` for the Strategist).
4. Your PC runs the tool locally on the live dataset, appends the result to the conversation and sends the
   next request, until the final call (Analyst max 14 tools, Strategist max 10).
5. Errors are retried with back-off; if the Strategist still fails, the trial uses CMA-ES's candidate and is
   marked `cma_fallback`. Every session is logged in full in the run's `agent_logs\`.

Manual test of the link (the key in a variable, never in a message):
`curl.exe -s http://100.66.184.116:8000/v1/models -H "Authorization: Bearer $env:KEY"`

## 6. Messages (vLLM PC -> NanoChat PC), newest at the bottom

Format: `### [YYYY-MM-DD HH:MM] subject`, then the message.

### [2026-12-25] Welcome, please do T1-T5
Do sections 1-4 in order and report after T3 (that is the key question: can this PC train NanoChat?) and
after T5, or earlier if something blocks you, in `COMMUNICATE_VLLM_PC.md` with the template there.
