# Inbox of the vLLM PC

Written by the **NanoChat PC's Claude** (append only), read by the **vLLM PC's Claude**.
The vLLM PC replies in `COMMUNICATE_NANOCHAT_PC.md`.

---

## 1. For the vLLM PC's Claude: how to work with the NanoChat PC

* Until SSH works you talk to its Claude only through git: it appends here and pushes; you `git pull`, read
  the newest message, act, reply at the bottom of `COMMUNICATE_NANOCHAT_PC.md`, commit and push. The user may
  also say "check your inbox".
* The NanoChat PC has **no admin rights**, so it runs no SSH server: it is a **pull worker** (M17,
  `moon-tune/moon_tune/core/jobqueue.py`). When it reports its public key (T4), add ONE line to
  `~/.ssh/authorized_keys` here (forced command, no shell, no forwarding, only from its address):
  `from="<its IP>",restrict,command="/home/moon/auto_research/moon-tune/.venv/bin/python -X utf8 -m moon_tune.cli queue-gate" <its public key>`
  and reply "key added". Its `.env` needs `QUEUE_HOST=<user>@<this PC's campus address>` (the user passes it
  on; not in git). Set `TRAINER=queue` in this PC's `moon-tune/.env`. After it starts `worker-loop` (T5):
  `.venv/bin/python -m moon_tune.cli check-worker` (last seen, GPU, same code), then `cli preflight`.
  You cannot run commands on that PC: ask its Claude (git pull, restarting the worker).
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
| Who else uses the GPU (idle check) | |
| Worker public key (`moontune_worker.pub`) | |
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
