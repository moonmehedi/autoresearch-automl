"""CMA-ES backend via Optuna's CmaESSampler."""

from __future__ import annotations

from typing import Any

import optuna
from ConfigSpace import ConfigurationSpace

from autoresearch_automl.backends.cma_resume import replay_via_ask_tell
from autoresearch_automl.backends.optuna_backend import OptunaBackend


class CmaESBackend(OptunaBackend):
    """Optuna backend using CMA-ES sampler."""

    @property
    def name(self) -> str:
        return "cma_es"

    def configure(
        self,
        space: ConfigurationSpace,
        objectives: list[str],
        budget_range: tuple[float, float] | None = None,
        seed: int = 0,
        **kwargs: Any,
    ) -> None:
        self._sampler = optuna.samplers.CmaEsSampler(seed=seed)
        super().configure(space, objectives, budget_range=budget_range, seed=seed, **kwargs)

    def replay(self, history: list[tuple[dict, float, dict]]) -> None:
        """Resume: rebuild the CMA-ES state (not just the trial list) by ask/tell replay."""
        replay_via_ask_tell(
            self._study, self._optuna_mapping, self._build_distributions(), history,
            objective=self._objectives[0], failure_penalty=self.FAILURE_PENALTY,
        )
