"""Starts a training script with a hard GPU-memory cap:  python gpu_guard.py train_xxx.py

Why (decision M20): on Windows (WDDM) the NVIDIA driver does not fail when a model needs more GPU memory than
the card has; it silently moves the overflow into system RAM ("shared GPU memory") and training slows down by
orders of magnitude. A trial that would fail with out-of-memory in a second on Linux then hangs for 30 minutes
and burns training budget. The cap makes PyTorch's allocator raise torch.OutOfMemoryError instead, exactly as on
Linux: cap = memory free when the trial starts - a margin (other users' programs on the shared GPU count).
train.py itself is not changed.
"""
import os
import runpy
import sys

import torch

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    margin = float(os.environ.get("MOONTUNE_GPU_MARGIN_GB", "0.75")) * 2**30
    frac = max(0.05, min(1.0, (free - margin) / total))
    torch.cuda.set_per_process_memory_fraction(frac)
    print(f"gpu_guard: cap_gb={frac * total / 2**30:.2f} total_gb={total / 2**30:.2f} "
          f"free_at_start_gb={free / 2**30:.2f}", flush=True)

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
