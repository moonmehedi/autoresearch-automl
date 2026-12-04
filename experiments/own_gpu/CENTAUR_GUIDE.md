# Understanding Centaur in this repository

Centaur = CMA-ES proposes every trial; on some trials an LLM replaces the proposal. CMA-ES learns from all results.

## Reading order
1. `autoresearch_automl/core/runner.py`, `run()`: the loop (suggest, inject into train.py, train, tell, save).
2. `autoresearch_automl/backends/centaur_backend.py`:
   - `configure`: creates the Optuna study with `CmaEsSampler`.
   - `suggest`: asks CMA-ES, then calls `_should_use_llm`.
   - `_should_use_llm`: after 10 warm-up trials, every 3rd trial (ratio 0.3).
   - `_suggest_llm`: builds `SUGGEST_PROMPT`, calls the model, parses JSON.
   - `_extract_cma_state`, `_format_cma_analysis`: what the LLM is told about CMA-ES (mean, sigma, covariance, top trials).
   - `_clamp_to_space`: missing values get defaults, numeric values are clipped to range.
   - `_override_trial_params`: CMA-ES is told the config the LLM chose.
   - `tell`, `_flush_llm_log`: record the result and the LLM call.
3. `core/search_space.py`, `core/config_injector.py`, `core/objective.py`, `tracking/results_db.py`.
4. `backends/cma_es_backend.py` (the no-LLM comparison) and `backends/cma_resume.py` (restores CMA-ES state on resume).

An LLM error is not replaced by the CMA-ES proposal: the trial is marked failed and the run continues.

## Files in this folder
- `train_patched.py`: the `train.py` actually trained. The `autoresearch` submodule still points upstream, so apply
  `train_blackwell.patch` inside `autoresearch/` to run it.
- `results/*/trials.jsonl`: one line per saved trial (`val_bpb` 100 means failed).
- `results/centaur_seed0/llm_calls/`: prompt (`messages`), reply (`response`) and result of logged LLM trials.
- `REPRODUCTION_DECISIONS.md`: why things were changed. It is a chronological log; later updates supersede earlier text.

## Results (one seed each, 10 h training time, RTX PRO 5000 Blackwell)
| Method | Trials | Failed | Best val_bpb |
|---|---|---|---|
| CMA-ES | 127 | 7 | 1.0862 |
| Centaur (Qwen3.5-0.8B) | 128 | 8 | 1.0899 |

The gap is about the same as the gap between two runs of the identical starting config, so neither method is shown to be better.

## Known limitations
- The prompt hardcodes "GPU: H200", and `AVAILABLE_VRAM` was not set (default "~120GB"), while training was capped near 34 GB.
- The 0.8B model returned unparseable JSON twice.
- `DEVICE_BATCH_SIZE` range was narrowed to 8-32, so numbers are not comparable with the paper.
