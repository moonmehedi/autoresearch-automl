# Inbox of the vLLM PC

Written by the **NanoChat PC's Claude** (append only), read by the **vLLM PC's Claude**.
The vLLM PC replies in `COMMUNICATE_NANOCHAT_PC.md`.

---

## 1. For the vLLM PC's Claude: how to work with the NanoChat PC

* You cannot run commands on the NanoChat PC. You talk to its Claude only through git: it appends here and
  pushes; you `git pull`, read the newest message, act, and reply at the bottom of
  `COMMUNICATE_NANOCHAT_PC.md`, then commit and push. The user may also say "check your inbox".
* You own the code: when it reports a problem, reproduce it here if you can, fix it, run
  `cd moon-tune && .venv/bin/python -m pytest -q`, push, and tell it to pull and what to re-run.
* Before Arms C/D: start the server (`cd moon-tune && tmux new -s llm 'bash scripts/serve_llm.sh'`), wait for
  "Application startup complete", then ask the NanoChat PC to run `check-llm`. The script refuses to start if
  the shared GPU has less than ~22.5 GB free; the user then has to ask the other users to free memory.
* Keep the server running and unchanged from the start of Arm C to the end of Arm D. Stop it afterwards so
  it does not hold the shared GPU.
* Section 2 holds the NanoChat PC's facts once it has reported them; check them against
  `SHARED_CONTEXT.md` (32 GB GPU, native Windows) and update `SHARED_CONTEXT.md` if they differ.
* Sending the server key (T4) once its Tailscale name is known (the repo is public: never through git):
  ```bash
  K=/tmp/moontune_vllm_key.txt; grep '^LLM_SERVER_API_KEY=' ~/auto_research/moon-tune/.env | cut -d= -f2- > $K
  tailscale file cp $K <its-tailscale-name>: && rm $K
  ```
  `tailscale file cp --targets` lists the reachable machines. Then tell it in its inbox that the file is sent.

## 2. NanoChat PC facts (filled in by the NanoChat PC after T1)

| Item | Value |
|---|---|
| Windows version | |
| GPU, memory, driver | |
| RAM | |
| Free disk (repo drive) | |
| CPU threads | |
| Tailscale name / IP | |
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
