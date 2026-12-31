# Shared context for Claude sessions working on Moon-Tune

**Read this before doing anything in this repo.** Decisions are append-only (newest at the bottom); a
reversed decision gets a new entry. Keep personal details out of this file. Commit or push only when the
user asks. Background before this repo: `../autoresearch-automl/SHARED_CONTEXT.md` (decisions D1-D12).
Cross-project and two-PC knowledge: `../SHARED_CONTEXT.md`; PC-to-PC messages: `../COMMUNICATE_*.md`.

## 1. Goal

Test the hypothesis that an LLM needs the base model's *training dynamics* to choose good hyperparameters.
Task: NanoChat (`nanochat/train.py`, 300 s per trial, minimise val_bpb) on PC-1 (RTX PRO 5000 Blackwell, 48 GB).
Direction 1 (now): dynamics in the prompt, through agents with tools. Direction 2 (later): fine-tuning.

## 2. Decision log

**M1 (2026-12-23). New repo `moon-tune`; code reused from autoresearch-automl by copying.**
Copied unchanged: `core/search_space.py`, `core/config_injector.py`, `optim/cma_resume.py`, `nanochat/prepare.py`,
and the flex_attention-patched `train.py` (identical to `experiments/own_gpu/train_patched.py`).
*Why:* a frozen, self-contained copy cannot change under the runs.

**M2. Three arms, seed 0 first: A `cma_es`, C `agent_fixed`, D `agent_decide`** (user's choice). No
"Centaur without dynamics" arm, so C vs A cannot separate "LLM helps" from "dynamics help"; the Stage 2
feasibility check covers part of that.

**M3. Two LLM agents: Analyst (after every trial from warm-up end) and Strategist (decision turns).**
*Why:* with one agent, Arm C would analyse only every 3rd trial. More agents = more calls, more variance,
harder attribution. Warm-up 10 trials (as Centaur). Arm C schedule: trials 10, 13, 16, ...

**M4. Recorder in train.py (`nanochat/dynrec.py`), on for EVERY arm.** Changes to train.py: recorder
created before `torch.compile`; weight snapshot on every 10th step measured and subtracted from `dt`;
`model.zero_grad` moved below the timed region; a test-only `MOONTUNE_TIME_BUDGET` override.
The probe uses an explicit eager forward (no hooks: hooks on compiled modules can force recompiles).
FREEZE train.py and dynrec.py once real runs start.

**M5. CMA-ES is told the config REALLY trained (after power-of-2 snapping, or the agent's).** The old live
`cma_es` told its raw sample. Same rule in all arms. `tests/test_cma.py` proves the proposals equal the old
backend's for the same history.

**M6. Failed trials cost their wall time from the budget** (old runner's convention); successful ones
their `training_seconds`.

**M7. Agents' sandbox: bubblewrap, read-only filesystem, no network, 60 s, 6 GB.** Every code + output logged.

**M8. Reading other runs' data (`--reference-run`) is OFF for the A/C/D comparison.** It would give an arm
another run's trials for free.

**M9. LLM: `qwen/qwen3.8-27b` on Groq** (user's choice), provider switchable to vLLM (PC-2) in `.env`.
The key lives only in `.env` (git-ignored, mode 600).

**M10. Stage 2 feasibility uses only the first 30 % of each trial's dynamics.** Full-run features include
the final training loss, which nearly equals the answer.

**M11 (2026-12-25). Machines swapped: training moves to the Windows PC (WSL2), the LLM to the Linux PC.**
NanoChat PC (Windows 11 + WSL2 Ubuntu, ~32 GB GPU) runs everything except the LLM: CMA-ES, agents, tools,
sandbox, training, data. vLLM PC (this Linux PC, RTX PRO 5000 48 GB) runs only vLLM. They talk over
Tailscale (vLLM PC = 100.66.184.116). Setup: `docs/TWO_PC_SETUP.md`.
*Why:* the user's choice; also the Linux PC is shared and was overloaded (noisy step times), which hurts
training far more than LLM serving. All three arms run on the NanoChat PC, so they stay comparable; results
from the Linux PC's GPU must not be mixed in.

**M12 (2026-12-25). LLM for Arms C and D: `RedHatAI/Qwen3.8-27B-INT4` on vLLM 0.34.0** (replaces Groq, M9).
Same base model as Groq's `qwen/qwen3.8-27b` (open weights, Apache-2.0), 4-bit weights (W4A16) + FP8 KV
cache, text only (`--language-model-only`), tool parser `qwen3_xml`, reasoning parser `qwen3` (thinking ON,
the reasoning is logged). *Why:* Groq's free tier allows 7,000 input tokens/min; C+D need ~20-25 M input
tokens. The FP8 model (31 GB) does not fit: other users keep ~24 GB of the 48 GB GPU busy, so vLLM gets 46 %
(~22 GB). Keep the server settings fixed between C and D.

**M13 (2026-12-25). The NanoChat PC has its own training environment `nanochat/.venv`** (`nanochat/pyproject.toml`,
same versions as autoresearch: torch 2.9.1 cu128). `TRAIN_PYTHON` empty = that interpreter. The GPU name
shown to the agents comes from nvidia-smi when `MOON_TUNE_GPU` is empty.

**M14 (2026-12-25). One git repo rooted at `auto_research/`: `autoresearch-automl/` and `moon-tune/` side by side**
(user's choice; remote `moonmehedi/autoresearch-automl`, branch `prompt-engineering`). Claude on either PC can
read the base project. Moon-Tune stays self-contained (own venvs, `.gitignore`, `.env`, CLAUDE.md, this file)
so it can later move to its own repo. The parent's `TWO_PC_SETUP.md` and `two_pc/` are for the old backends.

**M15 (2026-12-25). The NanoChat PC runs native Windows, not WSL2** (user's choice: VS Code + Claude extension are
there). Ported: venv paths (`Scripts\python.exe`), UTF-8 mode (the CLI re-runs itself with `-X utf8`; trainer and
sandbox children get `PYTHONUTF8=1`), machine load via `psutil`, the sandbox without bubblewrap/rlimits on Windows
(plain subprocess, 60 s timeout, output cap), `triton-windows` 3.5 for `torch.compile` (win32 only), and the bash
launchers replaced by CLI commands for every OS: `smoke` (20 s GPU test), `preflight`, `start` (restart loop).
*Untested on Windows until the NanoChat PC's T3:* torch.compile/flex_attention with triton-windows; it may need
MSVC Build Tools. The weaker Windows sandbox is acceptable: the code comes from our own model and reads our own
data; every call is logged. The server key travels by Taildrop, never git (the repo is public).

**M16 (2026-12-25). The experiment and all data move to the vLLM PC; the NanoChat PC is only a training worker
over SSH** (`moon_tune/core/remote.py`, `TRAINER=remote`). *Why:* the NanoChat PC has ~100 GB free; one arm needs
60-180 GB of checkpoints. The vLLM PC has ~1.2 TB, the LLM, and bubblewrap for the agents' sandbox (so the weaker
Windows sandbox of M15 is not used in runs), and the agents read the data locally. Per trial the worker trains
into `data/remote_trials/<job>/<trial>/`; the dynamics are copied back at once, the checkpoints in the background
during the next trial, then the worker's folder is deleted. Timings come from the worker, so transfers cost no
training budget (transfer seconds are recorded in `machine`). The worker refuses a trial if `train.py`,
`dynrec.py` or `prepare.py` differ (CRLF-normalised hashes). Unreachable worker: 3 tries, then the run stops
without recording the trial and `cli start` restarts it. SSH key: `~/.ssh/moontune_nanochat` (public part in
`../COMMUNICATE_NANOCHAT_PC.md`). Tested with the vLLM PC as its own worker (`REMOTE_HOST=local`).
The NanoChat PC needs no `.env` and no LLM key.

**M17 (2026-12-26). The NanoChat PC is a pull worker** (`moon_tune/core/jobqueue.py`, `TRAINER=queue`). *Why:* the
user has no admin rights on the NanoChat PC, so Windows' SSH server cannot be installed and M16's push mode
cannot reach it. Its port 22 is closed, but it reaches the vLLM PC's port 22 (tested 2026-12-26) and has the
built-in `ssh.exe`. So `cli worker-loop` there long-polls `next-job` over SSH, trains, and uploads the dynamics
(tar.gz), the result and the checkpoints (tar) with `put-files` / `put-result` / `finish`. On the vLLM PC the
worker's key runs only `cli queue-gate` (authorized_keys: `from=`, `restrict`, forced command). The gate allows
five verbs, checks names, takes the destination from its own job file, and unpacks with tarfile's `data` filter.
Queue: `data/queue/{pending,claimed,results}/<job>__<trial>.json`; claiming is an atomic rename. A claim silent
for timeout + 30 min goes back to pending. After an orchestrator restart, a queued, running or finished trial
is kept only if its config matches. An off worker makes the run wait; it does not fail. Tested: in-process
(`tests/test_jobqueue.py`) and over real SSH to this PC with a throwaway restricted key (round trip OK; a shell
command and port forwarding were refused). Push mode (M16) stays for a worker with an SSH server.

**M18 (2026-12-26). LLM for Arms C and D: `Qwen/Qwen3.8-27B-FP8`** (replaces INT4 of M12; same model, less lost to
compression; the user's choice). Served as `qwen3.8-27b-fp8` with `LLM_SERVER_GPU_UTIL=0.70`, max length 49152,
bf16 KV cache (FLASH_ATTN cannot read FP8 caches here). Tested 2026-12-26: weights 27.55 GiB, KV cache 5.1 GiB =
59,837 tokens, ~33 GiB in all; `check-llm` 3/3 OK (tool call 2.6 s). A 128k context or a 40 GB reservation does
not fit: other users' desktops and programs hold ~13 GB of this GPU, and pausing them would not free memory.
The live agent test of 2026-12-25 used INT4; C and D both use FP8. Server stopped after the test.

**M19 (2026-12-26). Run isolation and run order.** (1) The agents' `run_python` sandbox hides the whole project
folder (bwrap tmpfs over `~/auto_research`) and mounts back only the code, the venv and the agent's own run:
other arms' dynamics, the base work's results and `.env` are unreachable (tested). The fixed tools already read
only the run's own live dataset. (2) The Analyst's summary has no word limit any more (user's choice; the notes
files keep their caps of 12,000 / 8,000 characters). (3) Run order (user's choice): Arm C, then Arm D on the
NanoChat PC's RTX 5090; Arm A afterwards. The user wants Arm A on the vLLM PC; caution: a fixed 300 s budget
makes val_bpb GPU-dependent, so A on another GPU is not directly comparable with C/D (decide before A).

**M20 (2026-12-26). GPU-memory guard; Arm C restarted from scratch.** On Windows the driver moves GPU memory
overflow into system RAM instead of failing: Arm C's trial 1 (depth 20) did 0 steps in 15 min with 11.5 GB
"shared GPU memory". Such trials would burn up to 30 min of budget each instead of failing with out-of-memory in
seconds as on Linux. Now every trial starts through `nanochat/gpu_guard.py`, which caps PyTorch's allocator at
the memory free at trial start minus 0.75 GB (tested on the RTX 5090: OOM at 29 GB after 0.3 s). `train.py` is
unchanged; `gpu_guard.py` is in the code-hash check; each trial records `gpu_cap_gb` and `gpu_free_at_start_gb`.
The aborted Arm C (only the baseline trial) was discarded and restarted with the guard. Arm A runs on the
NanoChat PC too (user's choice), after D: chain C -> D -> A.

**M21 (2026-12-26). Higher process priority tried and switched off.** The user asked for our training to get the
GPU first. `gpu_guard.py` set HIGH CPU priority and HIGH WDDM GPU scheduling priority for the training process
(nobody else's process was touched). Result: the training took more of the GPU (85 % vs. the other VM's 17 %) but
ran 25 % SLOWER: 1.34 s/step vs. 1.07 s (preflight), 237 steps vs. 296 for the same baseline config (uniform, no
spikes). Switched off (MOONTUNE_HIGH_PRIORITY=0 by default); Arm C restarted again so all trials share conditions.

**M22 (2026-12-26). Stall watchdog for memory spills; Arm C continues.** Arm C's trial 7 (depth 16, device batch
16) spilled into system RAM despite the M20 cap: step 1 took 589 s (normal <= 1.1 s) and the trial sat 20 min.
Cause: PyTorch reported 30.12 GB free at the start of every trial, so the cap (29.37 GB) did not count the other
user's WSL VM, which held ~4.8 GB of the 32 GB card. The cap is computed once and cannot follow another program's
memory. Fix in `moon_tune/core/trainer.py` (not train.py): `StallWatch` reads `steps.jsonl` every 5 s and stops
the trial (whole process tree) when a step after step 0 takes > 30 s, no new step comes for > 120 s during
training, no first step comes within 600 s, or the run does not exit within 600 s after the last step. Normal
trials: step 0 10-12 s, later steps <= 1.1 s, largest gap 1.35 s, evaluation ~20-40 s, so no normal trial is hit
(tested). Such a trial is recorded as `oom` with error "GPU memory spill (stopped by watchdog): ...", like the
fast OOMs, so CMA-ES and the agents treat both alike. Trials 0-6 were not affected (they finished or OOMed fast),
so Arm C was not restarted; trial 7 was put back in the queue and retrained under the watchdog.

**M23 (2026-12-26). Analyst sessions must end with a real summary and an updated findings.md.** The first
Analyst session (before trial 10) was good (14 tool calls, its own memory model fitted in run_python, a 2.8k
summary). The next two hit the 14-call limit, were forced into `finish_analysis` without being told why, and
submitted "placeholder" and a 114-character opening line as their summary. Since the Analyst never wrote
findings.md (only the Strategist wrote the scratchpad), its knowledge was lost and the Strategist of trial 13
would have received "placeholder". Fixes (`agents/llm.py`, `agents/roles.py`, `agents/prompts.py`):
the model sees "N tool call(s) left" in the last 3 tool results, and a message when the limit is reached; then it
may still call write_notes before its final call; `finish_analysis` is refused if the summary is under 300
characters or findings.md was not updated in the session; the Analyst's brief now shows its previous summary;
a hard stop at limit + 8 calls. Arm C was paused before trial 13 (no Strategist session used a bad summary),
`state.json` was reset to the trial-10 session's summary with `last_analyzed` = 9, so the next session studies
trials 10-12 again. Trials themselves were not touched; Arm C resumes (its trials 10-12 had one good Strategist
session and CMA-ES trials, unaffected by the bug).

**M24 (2026-12-31). The LLM server runs only while an agent arm runs; otherwise its GPU memory is free.** The
user's rule: when the experiment does not use the vLLM PC's shared GPU, others must be able to use it. vLLM holds
~34 GB for as long as it runs, so `moon_tune/llm_server.py` now manages it (systemd user unit `moontune-llm`):
`cli start` for Arm C or D starts it and waits until it answers (~1 min), and stops it when the run ends, is
stopped (SIGTERM) or fails; Arm A stops it. A reaper unit (`moontune-llm-reaper`) stops it after
`LLM_IDLE_STOP_MIN` (10) minutes without a `moon_tune.cli` agent process, which also covers kills and pauses.
Same model and settings every time, so C and D still see the same LLM (it is restarted between them).
Cost: freed memory may be taken by others; then the start waits and retries every 5 min. vLLM needs ~35.8 GB free
to start (`serve_llm.sh` now asks for 1.5 GB above `LLM_SERVER_GPU_UTIL`: a start with 34.9 GB free failed with
a KV cache 0.15 GB short of `LLM_SERVER_MAX_LEN`). Max length is not lowered: the longest agent sessions are close
to 49k tokens, and Arm C is mid-run. `LLM_AUTO_SERVE=0` restores manual control. The NanoChat PC already frees its
GPU: each trial is a separate process, and the idle worker holds no GPU memory.

## 3. Status (2026-12-23)

* Built and tested: recorder (smoke-tested on the GPU), live store + 30 features, toolset, sandbox, two
  agents, orchestrator (3 arms, resume, fallback), feasibility check, launcher. `pytest`: 12 pass.
* Groq: model and tool calling verified. **Blocker:** this key's tier allows 7,000 input tokens/min and
  ~100 requests per window; one agent request is ~7-8k tokens and a run needs ~1,000-2,000 requests.
  Arms C and D cannot run on this tier. Options: Groq Dev Tier, or vLLM on PC-2. Waiting for the user.
* **Blocker for timing:** on 2026-12-23 PC-1 was overloaded by another user's jobs (RAM 119/123 GB, swap
  full, load ~400 on 32 cores). Step times spiked (5 s, 100 s against 1.25 s), so trials would train less
  than on a quiet machine. Each trial now records load and free RAM before and after (`machine` field).
  Run `scripts/preflight_trial.sh` on a quiet machine before Arm A.
* Recorder overhead under that load: 205 s wall for 34 steps (not training time). Measure again on a
  quiet machine with the preflight.
* Not started: Arm A run, feasibility check, Arms C and D.

## 4. Status (2026-12-25)

* 2026-12-25: repo re-rooted (M14). The NanoChat PC clones the repo into `~/auto_research`, branch
  `prompt-engineering`, and works in `moon-tune/`.
* vLLM PC: model downloaded, `scripts/serve_llm.sh` written; server settings and a new API key in `.env`.
  (Superseded by M18: FP8.) Tested 2026-12-25: server starts (model 16.7 GiB + 53k-token cache, ~22 GB of the GPU), `check-llm` 3/3 OK
  over Tailscale. FlashInfer needs nvcc (missing), so the server uses FLASH_ATTN with a bf16 cache.
  Server stopped afterwards so it does not hold the shared GPU; start it again before Arm C.
* Live agent test (real LLM, fake trainer, Arm D, warm-up 3, 2 agent trials): both agents worked, used
  tools and run_python, and the Strategist overrode CMA-ES with reasons. Per agent trial: ~260k prompt
  + ~19k completion tokens, ~7-8 min (Analyst used its full 14 tools on the first trial). Over ~110 trials
  this adds ~13-14 h of wall time to Arm D (not training budget), so D takes ~1 day, C ~20 h.
* 2026-12-26: NanoChat PC (RTX 5090 32 GB, no admin rights) can reach this PC on port 22; its own port 22 is
  closed. So it becomes a pull worker (M17). It showed 8.9 GB / 47 % GPU use with nothing of ours running: to
  be explained before Arm A. Next: its Claude does T1-T4, I add its key, it starts `worker-loop`, then preflight.

* 2026-12-26: NanoChat PC set up and controlled over SSH from the vLLM PC (the user got admin; OpenSSH
  from Microsoft's MSI; firewall only from the vLLM PC). CUDA needed driver 576.88 (621.14 crashed in cuInit).
  Worker runs as scheduled task `moontune-worker` (S4U, at startup, restarts on failure; log
  `data\worker\worker.log` there); this PC has `TRAINER=queue`.
* 2026-12-26 preflight through the queue: status ok, val_bpb 1.109847, 301.0 s training, 352 s wall, 292 steps,
  11.43 GB peak, 494k tok/s, recorder overhead 3.3 s, dynamics transfer 0.3 s, 5 checkpoints (482 MB) arrived.
  Ready for Arm A on the user's GO. Methodology for the paper: `docs/METHODOLOGY.md`.

## 5. Messages between the PCs

Moved to the repo root: `../COMMUNICATE_NANOCHAT_PC.md` (to the NanoChat PC) and `../COMMUNICATE_VLLM_PC.md`
(to the vLLM PC).
