"""CMA-ES port: same proposals as autoresearch-automl's cma_es backend for the same history; resume works."""

import json
import sys
from pathlib import Path

import pytest

from moon_tune.core.search_space import SearchSpaceBuilder, snap_to_power_of_2
from moon_tune.optim.cma import CMA
from moon_tune.settings import NANOCHAT_DIR, REPO

OLD_REPO = REPO.parent / "autoresearch-automl"   # sibling folder in the same git repo
OLD_TRIALS = OLD_REPO / "results" / "cma_es" / "seed_0" / "trials.jsonl"


def space():
    return SearchSpaceBuilder(NANOCHAT_DIR / "train.py").build_configspace()


def history(n):
    rows = [json.loads(l) for l in OLD_TRIALS.read_text().splitlines()][:n]
    return [(r["config"], r["val_bpb"]) for r in rows]


@pytest.mark.skipif(not OLD_TRIALS.exists(), reason="old repo results not available")
def test_same_proposals_as_autoresearch_automl():
    sys.path.insert(0, str(OLD_REPO))
    from autoresearch_automl.backends.cma_es_backend import CmaESBackend
    from autoresearch_automl.core.search_space import SearchSpaceBuilder as OldBuilder

    hist = history(40)
    old = CmaESBackend()
    old.configure(OldBuilder(NANOCHAT_DIR / "train.py").build_configspace(), ["val_bpb"], (60, 300), seed=0)
    old.replay([(c, 300.0, {"val_bpb": v}) for c, v in hist])
    new = CMA(space(), seed=0)
    new.replay(hist)
    for step in range(6):                                 # continue in lock-step for a few trials
        a, _ = old.suggest()
        b = new.ask()
        assert a == b, f"proposal {step} differs"
        old._study.tell(old._pending_trial, values=1.2 + 0.01 * step)   # old live tell (no override)
        new.tell(b, 1.2 + 0.01 * step)                    # raw candidate -> same as old live behaviour
        old._pending_trial = None


def test_resume_gives_same_state_as_uninterrupted():
    sp = space()
    vals = [1.30, 1.25, None, 1.22, 1.28, 1.21, 1.24, 1.19, 1.26, 1.18, 1.20, 1.23, 1.17]
    live = CMA(sp, seed=3)
    base = snap_to_power_of_2({hp.name: hp.default_value for hp in sp.values()})
    live.seed_baseline(base, 1.35)
    hist = [(base, 1.35)]
    for v in vals:
        cfg = snap_to_power_of_2(live.ask())
        live.tell(cfg, v)
        hist.append((cfg, v))
    resumed = CMA(sp, seed=3)
    resumed.replay(hist)
    assert live.ask() == resumed.ask()
    s1, s2 = live.state(), resumed.state()
    assert s1["initialised"] and s1["sigma"] == pytest.approx(s2["sigma"])
    assert s1["mean_config"] == s2["mean_config"]
    assert set(s1["mean_config"]) == set(s1["dims"])


def test_ask_tell_discipline():
    c = CMA(space(), seed=0)
    c.ask()
    with pytest.raises(RuntimeError):
        c.ask()
