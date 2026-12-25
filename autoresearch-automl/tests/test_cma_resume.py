"""Resuming CMA-ES / Centaur must restore the CMA-ES state, not restart it."""
import pickle
from pathlib import Path

import numpy as np
import optuna
import pytest

from autoresearch_automl.backends.cma_es_backend import CmaESBackend
from autoresearch_automl.backends.centaur_backend import CentaurBackend
from autoresearch_automl.core.search_space import KARPATHY_STARTING_CONFIG, SearchSpaceBuilder, snap_to_power_of_2

optuna.logging.set_verbosity(optuna.logging.ERROR)
TRAIN_PY = Path(__file__).parent.parent / "autoresearch" / "train.py"


def _objective(c):
    return 1.0 + sum((np.log10(abs(v) + 1e-9) - 0.3) ** 2 * 0.01 for v in c.values()
                     if isinstance(v, (int, float)) and not isinstance(v, bool))


def _make(cls, space):
    b = cls(llm_ratio=0.0) if cls is CentaurBackend else cls()
    b.configure(space, ["val_bpb"], budget_range=(300, 300), seed=0)
    return b


def _run(b, hist, n):
    for _ in range(n):
        c, _ = b.suggest()
        c = dict(c)
        v = _objective(c)
        b.tell(c, 300, {"val_bpb": v})
        hist.append((c, 300, {"val_bpb": v}))


def _cma_state(b):
    for t in reversed(b._study.trials):
        parts = {int(k.split(":")[-1]): v for k, v in t.system_attrs.items() if k.startswith("cma:optimizer:")}
        if parts:
            o = pickle.loads(bytes.fromhex("".join(parts[i] for i in sorted(parts))))
            return o.generation, float(o._sigma), np.array(o._mean)
    return None


@pytest.mark.parametrize("cls", [CmaESBackend, CentaurBackend])
def test_resume_restores_cma_state(cls):
    space = SearchSpaceBuilder(TRAIN_PY).build_configspace()
    base = snap_to_power_of_2(dict(KARPATHY_STARTING_CONFIG))
    first = (base, 300, {"val_bpb": _objective(base)})

    a = _make(cls, space)
    a.seed_trial(*first)
    _run(a, [first], 40)  # uninterrupted

    b = _make(cls, space)
    b.seed_trial(*first)
    hist = [first]
    _run(b, hist, 20)  # interrupted here ...
    c = _make(cls, space)
    c.replay(list(hist))  # ... resumed in a fresh process
    _run(c, hist, 20)

    ga, sa, ma = _cma_state(a)
    gc, sc, mc = _cma_state(c)
    assert gc == ga and gc > 1, "CMA-ES generation counter must continue, not reset"
    assert sc == pytest.approx(sa) and np.abs(ma - mc).max() < 1e-9
