"""The agents' shared memory across trials: notes/findings.md and notes/scratchpad.md.

findings.md   confirmed findings, each with its evidence (which trials, how many, correlation, ...)
scratchpad.md working notes: open questions, hypotheses to test, plans ("X gave Y, so try Z next")

Each agent session starts a fresh conversation; these two files are what carries knowledge from one
trial to the next. After every trial a copy is saved in notes/history/, so the evolution of the agents'
understanding can be replayed for the paper.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

FILES = {"findings": "findings.md", "scratchpad": "scratchpad.md"}
MAX_CHARS = {"findings": 12000, "scratchpad": 8000}   # hard cap per file, keeps briefs bounded

TEMPLATES = {
    "findings": "# Findings\n\nConfirmed patterns, each with evidence (trial ids, n, correlation, effect size).\n\n",
    "scratchpad": "# Scratchpad\n\nOpen questions, hypotheses to test, plans for the next trials.\n\n",
}


class Notes:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir) / "notes"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "history").mkdir(exist_ok=True)
        for key, fname in FILES.items():
            p = self.dir / fname
            if not p.exists():
                p.write_text(TEMPLATES[key])

    def path(self, which: str) -> Path:
        if which not in FILES:
            raise ValueError(f"notes file must be one of {list(FILES)}, got {which!r}")
        return self.dir / FILES[which]

    def read(self, which: str) -> str:
        return self.path(which).read_text()

    def write(self, which: str, text: str, mode: str = "append", author: str = "") -> str:
        p = self.path(which)
        if mode == "replace":
            new = text if text.lstrip().startswith("#") else TEMPLATES[which] + text
        elif mode == "append":
            stamp = time.strftime("%H:%M") + (f" {author}" if author else "")
            new = p.read_text().rstrip() + f"\n\n<!-- {stamp} -->\n" + text.strip() + "\n"
        else:
            raise ValueError("mode must be 'append' or 'replace'")
        if len(new) > MAX_CHARS[which]:
            return (f"REFUSED: {which} would be {len(new)} chars (limit {MAX_CHARS[which]}). "
                    f"Rewrite it shorter with mode='replace' (merge or drop outdated entries).")
        p.write_text(new)
        return f"ok: {which} now {len(new)} chars"

    def snapshot(self, trial_id: int) -> None:
        for key, fname in FILES.items():
            shutil.copy(self.dir / fname, self.dir / "history" / f"trial_{trial_id:04d}_{fname}")
