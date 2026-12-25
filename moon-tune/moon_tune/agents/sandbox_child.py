"""Runs inside the sandbox: preloads the live dataset, then executes the agent's code.

Usage (by sandbox.py only): python -I sandbox_child.py <repo> <run_dir> <refs.json> <code.py>

Ready-made names available to the agent's code:
  pd, np, stats (scipy.stats)        libraries (sklearn is importable too)
  trials                              this run's trials table (one row per trial, HPs + features)
  all_trials                          trials of this run + reference runs, with a 'run' column
  steps(ids=None, run="this")         per-step table      (ids: int or list; None = all trials)
  tensors(ids=None, run="this")       per-tensor table every 10 steps
  probes(ids=None, run="this")        probe table every 50 steps
  HP_NAMES, FEATURE_NAMES             column name lists
"""

import sys

repo, run_dir, refs_path, code_path = sys.argv[1:5]
sys.path.insert(0, repo)

import json                                    # noqa: E402
import warnings                                # noqa: E402

warnings.filterwarnings("ignore")

import numpy as np                             # noqa: E402
import pandas as pd                            # noqa: E402
from scipy import stats                        # noqa: E402

from moon_tune.dynamics.schema import FEATURES  # noqa: E402
from moon_tune.dynamics.store import LiveStore  # noqa: E402

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 60)
pd.set_option("display.precision", 5)

_store = LiveStore(run_dir, json.loads(open(refs_path).read()))
trials = _store.trials()
all_trials = _store.all_trials()
steps, tensors, probes = _store.steps, _store.tensors, _store.probes
FEATURE_NAMES = [f for f in FEATURES if f in trials.columns]
HP_NAMES = [c for c in trials.columns if c.isupper()]

code = open(code_path).read()
namespace = {k: v for k, v in globals().items() if not k.startswith("_") and k not in ("code", "code_path")}
exec(compile(code, "<agent_code>", "exec"), namespace)
