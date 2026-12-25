"""CMA-ES via Optuna's CmaEsSampler, with the same ask/tell cycle as autoresearch-automl's cma_es backend.

CMA-ES runs on EVERY trial of every arm: it always proposes a candidate (ask), and it is always told the
result of the config that was really trained (tell), also when an agent replaced its candidate. So CMA-ES
keeps learning from the whole trajectory, as in Centaur.

Equivalence with the earlier baseline: same sampler (CmaEsSampler(seed)), same search space, the baseline
config injected as a frozen trial, failures told as value 100.0. One deliberate difference: tell() always
reports the config that was REALLY trained (after power-of-2 snapping, or the agent's config). The old live
cma_es reported its raw sample; its resume path already reported the trained config. This rule is the
same in every Moon-Tune arm. tests/test_cma.py checks that, for the same history, the proposals are
identical to autoresearch-automl's cma_es backend after its (ask/tell) replay.
"""

from __future__ import annotations

import logging
import pickle
from typing import Any

import numpy as np
import optuna
from ConfigSpace import ConfigurationSpace

from moon_tune.core.search_space import configspace_to_optuna
from moon_tune.optim.cma_resume import override_trial_params, replay_via_ask_tell

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


class CMA:
    FAILURE_PENALTY = 100.0

    def __init__(self, space: ConfigurationSpace, seed: int):
        self.space = space
        self.seed = seed
        self.mapping = configspace_to_optuna(space)
        self.distributions = _distributions(self.mapping)
        self.study = optuna.create_study(sampler=optuna.samplers.CmaEsSampler(seed=seed), direction="minimize")
        self._pending: optuna.Trial | None = None

    # ---- ask / tell ------------------------------------------------------------------------------

    def ask(self) -> dict[str, Any]:
        """CMA-ES's next candidate. Must be followed by exactly one tell()."""
        if self._pending is not None:
            raise RuntimeError("ask() called twice without tell()")
        trial = self.study.ask()
        self._pending = trial
        return {name: getattr(trial, m["method"])(**m["kwargs"]) for name, m in self.mapping.items()}

    def tell(self, config_run: dict[str, Any], value: float | None) -> None:
        """Report the config that was REALLY trained (maybe an agent's) and its val_bpb (None = failed)."""
        if self._pending is None:
            raise RuntimeError("tell() without a pending ask()")
        override_trial_params(self.study, self._pending, config_run, self.distributions)
        self.study.tell(self._pending, values=value if value is not None else self.FAILURE_PENALTY)
        self._pending = None

    def seed_baseline(self, config: dict[str, Any], value: float | None) -> None:
        ok = value is not None
        self.study.add_trial(optuna.trial.create_trial(
            params=config, distributions=self.distributions, values=[value] if ok else None,
            state=optuna.trial.TrialState.COMPLETE if ok else optuna.trial.TrialState.FAIL))

    def replay(self, history: list[tuple[dict, float | None]]) -> None:
        """Resume: rebuild the full CMA-ES state from (config, val_bpb) pairs, baseline first."""
        replay_via_ask_tell(
            self.study, self.mapping, self.distributions,
            [(c, 300.0, {"val_bpb": v} if v is not None else {}) for c, v in history],
            objective="val_bpb", failure_penalty=self.FAILURE_PENALTY)

    # ---- state for the agents --------------------------------------------------------------------

    def state(self) -> dict:
        """CMA-ES internals in readable units: mean as a config, sigma, covariance (+ correlations)."""
        n_done = len([t for t in self.study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        out: dict[str, Any] = {"n_trials_told": n_done, "initialised": False}
        opt = self._optimizer()
        if opt is None:
            return out
        names = sorted(n for n, m in self.mapping.items() if m["method"] != "suggest_categorical")
        dists = {n: self.distributions[n] for n in names}
        from optuna._transform import _SearchSpaceTransform
        trans = _SearchSpaceTransform(dists, transform_step=True, transform_0_1=True)
        mean = np.asarray(opt._mean, dtype=float)
        sigma = float(opt._sigma)
        C = np.asarray(getattr(opt, "_C", np.eye(len(mean))), dtype=float)
        out.update({"initialised": True, "generation": int(getattr(opt, "generation", -1)),
                    "sigma": sigma, "dims": names})
        try:
            out["mean_config"] = {k: _native(v) for k, v in trans.untransform(np.clip(mean, 0, 1)).items()}
        except Exception as e:                                   # never let a display detail break a run
            out["mean_config_error"] = str(e)
        out["mean_unit"] = dict(zip(names, np.round(mean, 4).tolist()))
        std = np.sqrt(np.clip(np.diag(C), 1e-30, None))
        out["std_unit"] = dict(zip(names, np.round(sigma * std, 4).tolist()))
        corr = C / np.outer(std, std)
        pairs = [(names[i], names[j], float(corr[i, j])) for i in range(len(names)) for j in range(i + 1, len(names))]
        pairs.sort(key=lambda p: -abs(p[2]))
        out["strongest_correlations"] = [{"a": a, "b": b, "corr": round(c, 3)} for a, b, c in pairs[:8]]
        out["covariance"] = np.round(C, 4).tolist()
        return out

    def _optimizer(self):
        """Unpickle the CMA optimizer that Optuna stores, split across trial system attrs."""
        for trial in reversed(self.study.trials):
            parts = {int(k.split(":")[-1]): v for k, v in trial.system_attrs.items() if k.startswith("cma:optimizer:")}
            if parts:
                try:
                    return pickle.loads(bytes.fromhex("".join(parts[i] for i in sorted(parts))))
                except Exception as e:
                    logger.debug("could not unpickle CMA optimizer: %s", e)
                    return None
        return None


def _distributions(mapping: dict) -> dict:
    out = {}
    for name, m in mapping.items():
        kw = m["kwargs"]
        if m["method"] == "suggest_float":
            out[name] = optuna.distributions.FloatDistribution(kw["low"], kw["high"], log=kw.get("log", False))
        elif m["method"] == "suggest_int":
            out[name] = optuna.distributions.IntDistribution(kw["low"], kw["high"], log=kw.get("log", False))
        else:
            out[name] = optuna.distributions.CategoricalDistribution(kw["choices"])
    return out


def _native(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v
