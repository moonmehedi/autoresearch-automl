# Instructions for Claude in this repo

1. Read `SHARED_CONTEXT.md` before doing anything: decisions, reasons, current status.
2. Record every new decision and status change there (append-only decision log).
3. Never edit `nanochat/train.py` or `nanochat/dynrec.py` once comparison runs have started.
4. Never commit `.env` (it holds the API key). Commit or push only when the user asks.
5. `.venv/bin/python -m pytest -q` must pass before any run is started.
6. Two PCs (see `docs/TWO_PC_SETUP.md`): the NanoChat PC (native Windows, no admin) only trains, as a pull worker
   (`worker-loop`); the vLLM PC (Linux) runs the orchestrator, agents and LLM, stores all data and owns the code. Follow `../CLAUDE.md` (who may edit what) and talk through
   `../COMMUNICATE_*.md`. On Windows the venv's Python is `.venv\Scripts\python.exe` (rule 5 too).
7. Never put API keys, the server key or personal details in tracked files.


