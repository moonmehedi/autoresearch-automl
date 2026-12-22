# Two-PC setup: vLLM on PC-2, NanoChat training on PC-1

The experiment is split across two computers that talk over the local network:

```
   PC-1  (48 GB GPU)                                    PC-2  (32 GB GPU)
 ┌──────────────────────────────────┐                ┌───────────────────────────┐
 │ centaur_supervisor.py            │                │ vLLM server               │
 │  └─ autoresearch_automl CLI      │   HTTP request │  serves Qwen/Qwen3.5-0.8B │
 │       ├─ CMA-ES (every trial)    │ ─────────────► │  on port 8000             │
 │       ├─ Moon-Tune LLM turn (30%)│ ◄───────────── │  (OpenAI-compatible API)  │
 │       └─ train.py  (NanoChat,    │   JSON config  │                           │
 │          5 min per trial, GPU)   │                │                           │
 └──────────────────────────────────┘                └───────────────────────────┘
```

* **PC-2** does only one thing: answers "which hyperparameters next?" questions with the LLM.
* **PC-1** does everything else: CMA-ES, building the prompt, training NanoChat, saving results.
  Training may use **the whole PC-1 GPU** (no memory cap), because vLLM no longer shares it.
* The comparison is **Moon-Tune** (the proposed method, backend `moon_tune`) against **plain CMA-ES**
  (backend `cma_es`). Both run on PC-1, one after the other.
* They connect through `http://<PC-2 IP>:8000/v1`, protected by a shared API key.

All settings for both PCs are in **one file**, `two_pc/two_pc.env` (you make it from `two_pc/two_pc.env.example`).

---

## Branches

| Branch | What it is for |
|---|---|
| `main` | The state before the two-PC split (unchanged). |
| `prompt-engineering` | Direction 1: put training dynamics into the Moon-Tune prompt. Use this one now. |
| `Finetuning-LLM` | Direction 2: fine-tune an LLM on training dynamics. Same starting code as `prompt-engineering`. |

Both new branches currently contain the same two-PC setup. They will grow apart as you work on each direction.

---

## Part A: PC-2 (vLLM machine), one-time setup

**A1. Get the code.** PC-2 only runs vLLM, so it does not need the `autoresearch` submodule or the training data.

```bash
git clone https://github.com/moonmehedi/autoresearch-automl.git
cd autoresearch-automl
git checkout prompt-engineering
```

**A2. Install vLLM** in its own Python environment. PC-1 uses vLLM 0.34.0 with Python 3.12; use the same.

```bash
python3.12 -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install vllm==0.34.0
deactivate
```

**A3. Write the settings file.**

```bash
cp two_pc/two_pc.env.example two_pc/two_pc.env
hostname -I                    # the first address is PC-2's LAN IP, e.g. 192.168.1.50
openssl rand -hex 16           # prints a random API key
nano two_pc/two_pc.env         # put the IP into PC2_IP and the key into API_KEY
```

**A4. Open port 8000 for PC-1 only** (only if PC-2 has a firewall; `sudo ufw status` shows it).

```bash
sudo ufw allow from <PC-1 IP> to any port 8000 proto tcp
```

## Part B: PC-1 (training machine), one-time setup

PC-1 already has everything installed (`.venv`, `autoresearch/.venv`, the data, and the patched `train.py`).

```bash
cd ~/auto_research/autoresearch-automl
git fetch origin
git checkout prompt-engineering
cp two_pc/two_pc.env.example two_pc/two_pc.env
nano two_pc/two_pc.env         # SAME PC2_IP, API_KEY and MODEL as on PC-2
```

---

## How to start vLLM (on PC-2)

```bash
cd autoresearch-automl
tmux new -s vllm               # optional: keeps it running if you close the terminal / SSH
bash two_pc/pc2_start_vllm.sh
```

Wait for `Application startup complete` (1–2 minutes; the first start also downloads the model).
Keep it running for the whole experiment. Leave tmux with `Ctrl+b` then `d`; come back with `tmux attach -t vllm`.
Stop the server with `Ctrl+C`.

## How to start autoresearch (on PC-1)

**1. Check the connection** (takes a few seconds):

```bash
cd ~/auto_research/autoresearch-automl
bash two_pc/pc1_check_vllm.sh
```

All three lines must say `OK`.

**2. Start the experiment** (one at a time: each uses the whole GPU):

```bash
bash two_pc/pc1_start_experiment.sh moon_tune 0 10   # method, seed, training hours
# when it has finished:
bash two_pc/pc1_start_experiment.sh cma_es 0 10      # the baseline, same seed and hours
```

* `moon_tune`: the proposed method (CMA-ES + the LLM on PC-2). `cma_es`: plain CMA-ES (PC-2 not needed).
  `centaur` (the paper's method) still works too.
* It runs in the background, so you may close the terminal.
* Results go to **new** folders, so they never mix with the finished single-PC runs:
  `results/moon_tune_qwen3_5_0_8b_twopc/seed_<N>/` and `results/cma_es_twopc/seed_<N>/`.

**3. Watch it:**

```bash
tail -f results/moon_tune_qwen3_5_0_8b_twopc/seed_0/supervisor.log   # start/stop/restart events
tail -f results/moon_tune_qwen3_5_0_8b_twopc/seed_0/run.log          # trial by trial
wc -l   results/moon_tune_qwen3_5_0_8b_twopc/seed_0/trials.jsonl     # number of finished trials
```

**4. Stop it** (it finishes cleanly; starting it again later resumes from the last finished trial):

```bash
touch results/moon_tune_qwen3_5_0_8b_twopc/seed_0/STOP
```

**If PC-2 goes down during a run,** nothing is lost. The supervisor pauses, waits, and resumes by itself once vLLM is back.

---

## Rules that keep the results comparable

* **Moon-Tune and CMA-ES must run under identical conditions:** same `--mem-fraction 1.0` (whole GPU),
  same search space, same `train.py`, same seed list, same training hours.
* **Do not compare the new runs with the old single-PC runs** (`results/centaur_qwen3_5_0_8b/`, `results/cma_es/`).
  Those had a 0.72 memory cap and `DEVICE_BATCH_SIZE` 8–32; the new runs allow 8–64 and no cap.
* **Close other GPU programs on PC-1** before a run when you can: other users' desktops and browsers use
  about 8 GB of this GPU, and a trial that does not fit is recorded as out-of-memory.
* **Do not change `train.py`** between runs that you want to compare.
* Use the **same `MODEL`** for every Centaur run you compare. If you switch to a bigger model on PC-2, label it as a different method.

## Troubleshooting

| Message | Fix |
|---|---|
| `FAIL 1/3 no answer from .../health` | vLLM is not running or not finished starting on PC-2; wrong `PC2_IP`; or the firewall blocks port 8000 (Part A4). From PC-1, `ping <PC-2 IP>` should work. |
| `FAIL 2/3 model list did not contain ...` | `API_KEY` or `MODEL` differs between the two `two_pc.env` files. |
| `vLLM not reachable` in `supervisor.log` | The run is paused, waiting for PC-2. Start vLLM again; the run continues by itself. |
| vLLM on PC-2: `CUDA out of memory` at start | Lower `VLLM_GPU_UTIL` (e.g. 0.80) or `MAX_MODEL_LEN` (e.g. 16384) in PC-2's `two_pc.env`. |

---

## What each file does

| File | Runs on | In one sentence |
|---|---|---|
| `two_pc/two_pc.env.example` | both | Template for the shared settings (PC-2 IP, port, API key, model). Copy it to `two_pc.env`. |
| `two_pc/two_pc.env` | both | Your real settings. Ignored by git, so the key never goes to GitHub. |
| `two_pc/pc2_start_vllm.sh` | PC-2 | Reads the settings and starts the vLLM server so the network can reach it, with the API key and with Qwen's "thinking" mode off. |
| `two_pc/pc1_check_vllm.sh` | PC-1 | Three checks: PC-2 is reachable; key and model are right; the model answers. |
| `two_pc/pc1_start_experiment.sh` | PC-1 | Checks PC-2, reads the GPU name and free memory, picks a results folder, and starts `centaur_supervisor.py` in the background with PC-2's address and key and no memory cap. |
| `centaur_supervisor.py` | PC-1 | Existing crash-safe runner (works for all three methods). Accepts `--api-key` and `--backend moon_tune`, defaults to no memory cap, and always connects to the vLLM host directly (never through an HTTP proxy). |
| `autoresearch_automl/backends/moon_tune_backend.py` | PC-1 | The proposed method. For now it is Centaur's loop with a prompt naming the real GPU; the training dynamics will go into its `{dynamics}` slot. |
| `SHARED_CONTEXT.md` | both | Decisions and their reasons, shared between the Claude sessions on the two PCs. |
| `centaur_experiment.ipynb`, `cmaes_experiment.ipynb` | PC-1 | The cell that used to rewrite `centaur_supervisor.py` is switched off, so it cannot undo the two-PC changes. |
