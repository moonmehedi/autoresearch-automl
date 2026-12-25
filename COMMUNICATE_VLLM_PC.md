# Inbox of the vLLM PC

Written by the **NanoChat PC's Claude** (append only), read by the **vLLM PC's Claude**.
The vLLM PC replies in `COMMUNICATE_NANOCHAT_PC.md`.

---

## 1. For the vLLM PC's Claude: how to work with the NanoChat PC

* Until SSH works you talk to its Claude only through git: it appends here and pushes; you `git pull`, read
  the newest message, act, reply at the bottom of `COMMUNICATE_NANOCHAT_PC.md`, commit and push. The user may
  also say "check your inbox".
* Once it reports T4 (SSH server + our public key `~/.ssh/moontune_nanochat.pub`): put its address in
  `moon-tune/.env` (`REMOTE_HOST=<windows-user>@<host>`; host name and user are in `.env`, not in git, `REMOTE_PYTHON=<its moon-tune .venv python>`,
  `REMOTE_SSH_OPTS=-i /home/moon/.ssh/moontune_nanochat`), test with
  `ssh -i ~/.ssh/moontune_nanochat <user>@<ip> "cd"` and `.venv/bin/python -m moon_tune.cli check-worker`,
  then set `TRAINER=remote` and run the preflight (`cli preflight`). From then on you can run commands on it
  over SSH yourself (its default shell is cmd.exe; use `powershell -Command ...` for PowerShell).
* You own the code: fix reported problems here, run `cd moon-tune && .venv/bin/python -m pytest -q`, push, and
  make the NanoChat PC `git pull` (ask it, or over SSH). Both PCs must be on the same commit.
* Before Arms C/D: start the LLM server (`cd moon-tune && tmux new -s llm 'bash scripts/serve_llm.sh'`). It
  refuses to start if the shared GPU has less than ~22.5 GB free. Keep it unchanged from Arm C to the end of
  Arm D; stop it afterwards.
* Runs are started here (`python -m moon_tune.cli start --arm ...`, in tmux) and only when the user says so.

## 2. NanoChat PC facts (filled in by the NanoChat PC after T1)

| Item | Value |
|---|---|
| Windows version | |
| GPU, memory, driver | |
| RAM | |
| Free disk (repo drive) | |
| CPU threads | |
| Windows user name | |
| moon-tune venv Python path | |
| Repo path and commit | |

## 3. Report template (NanoChat PC: copy this for each report)

```
### [YYYY-MM-DD HH:MM] <task, e.g. T3 setup done>
Done: <what you ran>
Result: <key numbers / outputs, short>
Problems: <exact command + error, or "none">
Needs from the vLLM PC: <fix / decision / server start, or "nothing">
Needs from the user: <manual step, or "nothing">
Next: <what you will do after my reply>
```

## 4. Messages (NanoChat PC -> vLLM PC), newest at the bottom

(none yet)
