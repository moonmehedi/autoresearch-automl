"""Moon-Tune backend: the proposed method (CMA-ES + LLM, later with training dynamics in the prompt).

CURRENT STATE (stage 0)
  Moon-Tune = the Centaur loop (CMA-ES asks/tells on every trial; after 10 warm-up trials the LLM
  overrides CMA-ES on every 3rd trial), with one difference: the prompt describes THIS machine's GPU
  instead of the paper's H200, because the LLM uses the GPU size to judge out-of-memory risk.

NEXT STAGE (not done yet)
  Add the NanoChat training dynamics of past trials (loss curve, gradient norms, ...) to the prompt,
  at the {dynamics} placeholder below. The multi-agent part comes after that.

Moon-Tune is compared against plain CMA-ES (backend "cma_es") under the same train.py, search
space, GPU, memory setting, 300 s per trial and total training-time budget.
"""

from __future__ import annotations

import os

from autoresearch_automl.backends.centaur_backend import CentaurBackend

# Prompt for LLM turns. Identical to Centaur's except:
#   - the GPU line names the real GPU and its free memory (both come from environment variables
#     set by two_pc/pc1_start_experiment.sh; see _gpu_line below),
#   - a {dynamics} slot, empty for now, where training dynamics will be inserted later.
MOON_TUNE_PROMPT = """\
You are optimizing hyperparameters for a GPT-2 scale transformer trained on climbmix-400b-shuffle.
Goal: minimize val_bpb. {gpu_line}

Search space:
{space_description}

{cma_analysis}

Previous evaluations (last 20):
{history}

{incumbent_info}
{dynamics}

Use CMA-ES's analysis as guidance:
- If CMA-ES is converging (low sigma), exploit near its mean
- If sigma is large, CMA-ES is still exploring — help by using your transformer knowledge
- You can diverge from CMA-ES if you see patterns it might miss (e.g., OOM-prone regions, known good ratios)

Respond ONLY with a valid JSON object mapping HP names to values."""


class MoonTuneBackend(CentaurBackend):
    """Proposed method. Reuses all of Centaur's CMA-ES and LLM logic; only the prompt differs."""

    @property
    def name(self) -> str:
        # Used in trials.jsonl ("backend" field) and in the per-LLM-call log file names.
        return "moon_tune"

    @property
    def PROMPT_TEMPLATE(self) -> str:  # noqa: N802  (overrides Centaur's class attribute)
        # Centaur's _suggest_llm later calls .format() to fill {space_description}, {cma_analysis},
        # {history} and {incumbent_info}. We fill our own two slots first with str.replace.
        # Because .format() runs afterwards, any text we insert must not contain { or }
        # (write them as {{ and }}), or .format() will fail.
        return (MOON_TUNE_PROMPT
                .replace("{gpu_line}", self._gpu_line())
                .replace("{dynamics}", self._format_dynamics()))

    @staticmethod
    def _gpu_line() -> str:
        # MOON_TUNE_GPU   : GPU name, e.g. "NVIDIA RTX PRO 5000 Blackwell (48 GB)"
        # AVAILABLE_VRAM  : memory the training process can use, e.g. "~40GB"
        gpu = os.environ.get("MOON_TUNE_GPU", "NVIDIA RTX PRO 5000 Blackwell (48 GB)")
        vram = os.environ.get("AVAILABLE_VRAM", "~40GB")
        return f"GPU: {gpu}, {vram} free for training (anything larger crashes with out-of-memory)."

    def _format_dynamics(self) -> str:
        # Stage 0: no training dynamics yet. Later this returns a "## Training dynamics" block.
        return ""
