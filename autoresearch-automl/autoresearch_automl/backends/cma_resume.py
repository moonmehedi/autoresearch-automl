"""Resume support for CMA-ES based backends (cma_es, centaur).

Why this exists
---------------
Optuna's CmaEsSampler keeps its state (mean, sigma, covariance, generation counter) in *system attrs of the
trials it created via ask()*. Trials injected with ``study.add_trial()`` carry none of that, so the old
``replay()`` (frozen trials) silently restarted CMA-ES from scratch after every resume: it kept the trial
history but forgot everything it had learned.

``replay_via_ask_tell`` rebuilds the state properly: every historical trial after the baseline is pushed through
the same ``ask() -> (override params with what was actually evaluated) -> tell()`` cycle the live run used, so the
sampler's generation counter, mean, sigma and covariance continue where they stopped. It needs only trials.jsonl
(no extra state file), and the sampler seed makes the RNG consumption identical.

Only difference to an uninterrupted run: CMA-ES is told the *recorded* (snapped / LLM-chosen) config rather than its
raw sample. That is what was really evaluated, and it is what Centaur already did for LLM-chosen configs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import optuna

logger = logging.getLogger(__name__)


def override_trial_params(study: optuna.Study, trial: optuna.Trial, config: dict[str, Any], distributions: dict) -> None:
    """Make a pending trial carry ``config`` instead of what the sampler drew."""
    storage = study._storage
    trial_id = trial._trial_id
    for name, val in config.items():
        dist = distributions.get(name)
        if dist is None:
            continue
        if isinstance(dist, optuna.distributions.CategoricalDistribution):
            if val not in dist.choices:
                continue
            val = dist.choices.index(val)
        storage.set_trial_param(trial_id, name, val, dist)


def replay_via_ask_tell(
    study: optuna.Study,
    optuna_mapping: dict[str, dict],
    distributions: dict,
    history: list[tuple[dict, float, dict]],
    objective: str,
    failure_penalty: float,
    on_trial: Callable[[dict, float, dict], None] | None = None,
) -> int:
    """Replay ``history`` (baseline first) into ``study``; returns number of trials replayed."""
    n = 0
    for i, (config, budget, results) in enumerate(history):
        value = results.get(objective)
        ok = value is not None and value != float("inf")
        if i == 0:
            # trial 0 is the baseline: the live run injected it as a frozen trial (never asked from CMA-ES)
            study.add_trial(optuna.trial.create_trial(
                params=config, distributions=distributions,
                values=[value] if ok else None,
                state=optuna.trial.TrialState.COMPLETE if ok else optuna.trial.TrialState.FAIL,
            ))
        else:
            trial = study.ask()
            for hp_name, mapping in optuna_mapping.items():       # let the sampler draw (keeps its RNG/state in step)
                getattr(trial, mapping["method"])(**mapping["kwargs"])
            override_trial_params(study, trial, config, distributions)
            study.tell(trial, values=value if ok else failure_penalty)
        if on_trial:
            on_trial(config, budget, results)
        n += 1
    logger.info("Replayed %d trials via ask/tell (CMA-ES state restored)", n)
    return n
