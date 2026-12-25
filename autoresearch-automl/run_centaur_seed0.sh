#!/bin/bash
# Centaur (CMA-ES + Qwen3.5-0.8B via vLLM), seed 0, 10h training-time budget.
export PATH=/home/moon/auto_research/autoresearch-automl/autoresearch/.venv/bin:$PATH   # so the runner's plain "python" has torch/pyarrow
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=dummy
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export CUDA_MEM_FRACTION=0.72
cd /home/moon/auto_research/autoresearch-automl
exec /home/moon/auto_research/autoresearch-automl/.venv/bin/python -m autoresearch_automl.cli run --backend centaur --trials 9999 --budget-max 300 \
  --seed 0 --llm-model Qwen/Qwen3.5-0.8B --results-dir /home/moon/auto_research/autoresearch-automl/results/centaur_qwen3_5_0_8b/seed_0 --llm-ratio 0.3 --resume --time-budget 36000
