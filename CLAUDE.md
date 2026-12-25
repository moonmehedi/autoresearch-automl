# Instructions for every Claude session in this repo

This repo is worked on by **two Claude sessions on two PCs**. Find out which one you are first:

| | NanoChat PC | vLLM PC |
|---|---|---|
| Machine | native Windows (VS Code + Claude extension), 32 GB GPU | Linux, NVIDIA RTX PRO 5000 Blackwell 48 GB (shared with other users) |
| How to tell | Windows (`$env:OS` is `Windows_NT`) | `nvidia-smi` shows "RTX PRO 5000"; Tailscale IP 100.66.184.116 |
| Job | trains NanoChat, runs CMA-ES, the agents, their tools, all experiment data | serves the LLM (vLLM) for the agents; **owns the code and docs** |
| Your inbox | `COMMUNICATE_NANOCHAT_PC.md` | `COMMUNICATE_VLLM_PC.md` |
| You write to | `COMMUNICATE_VLLM_PC.md` (append only) | `COMMUNICATE_NANOCHAT_PC.md` and every other tracked file |

## Read before doing anything

1. `git branch --show-current` must print `prompt-engineering` (if not, see `SHARED_CONTEXT.md` section 0), then `git pull`
2. `README.md` (what the project is), then `SHARED_CONTEXT.md` (facts and rules both PCs share)
3. Your inbox file (table above), newest message at the bottom
4. Inside `moon-tune/`: `moon-tune/CLAUDE.md` and `moon-tune/SHARED_CONTEXT.md` (decisions M1...)

## Who may edit what (user's rule, 2026-12-25)

* **Only the vLLM PC's Claude edits tracked files** (code, scripts, docs, configs, these instructions).
* **The NanoChat PC's Claude edits no tracked file**, with one exception: `COMMUNICATE_VLLM_PC.md` (it appends
  its messages and fills in the facts table there), then commits **only that file** and pushes:
  `git add COMMUNICATE_VLLM_PC.md && git commit -m "NanoChat PC: <topic>" && git pull --rebase && git push`
* The NanoChat PC may create the untracked, git-ignored things its instructions require: `moon-tune/.env`,
  Python environments, the data cache, run folders (`moon-tune/data/`), logs.
* If something needs a code or doc change (a bug, a missing step, a wrong path), the NanoChat PC **does not
  patch it locally**. It describes the problem in a message (exact command, full error, what it tried); the
  vLLM PC fixes it, pushes, and replies; the NanoChat PC pulls.
* The vLLM PC's Claude commits and pushes its own changes and its messages (standing permission from the user).

## Always

* **The GitHub repo is public.** Never put API keys, the vLLM server key, passwords or personal details in any
  tracked file or message. The server key goes from the vLLM PC to the NanoChat PC by Tailscale file transfer
  (Taildrop), or the user pastes it into the session.
* Never commit `.env` files or `autoresearch-automl/two_pc/two_pc.env`.
* Stay on branch `prompt-engineering`. Branches `main` and `Finetuning-LLM` still have the old layout (the
  `autoresearch-automl` files at the root): do not check them out here.
* Do not start a long GPU run (Arm A, C or D) until a message in your inbox says to.
