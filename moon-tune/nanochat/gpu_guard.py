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

if os.name == "nt" and os.environ.get("MOONTUNE_HIGH_PRIORITY", "0") == "1":
    # OFF by default (M21): high CPU + WDDM GPU priority made training 25 % SLOWER on the RTX 5090 (1.34 vs 1.07 s/step,
    # 237 vs 296 steps, same config). Kept for reference; enable with MOONTUNE_HIGH_PRIORITY=1.
    # Was: high CPU priority class and high WDDM GPU scheduling priority for THIS process
    # only. Other users' programs keep running; they just get the GPU after us when both want it.
    import ctypes
    _k32, _gdi = ctypes.windll.kernel32, ctypes.WinDLL("gdi32")
    _h = ctypes.c_void_p(_k32.GetCurrentProcess())
    _cpu_ok = bool(_k32.SetPriorityClass(_h, 0x80))                       # HIGH_PRIORITY_CLASS
    _st = _gdi.D3DKMTSetProcessSchedulingPriorityClass(_h, ctypes.c_int(4)) & 0xFFFFFFFF   # D3DKMT ...HIGH
    print(f"gpu_guard: priority cpu_high={int(_cpu_ok)} gpu_high={int(_st == 0)}", flush=True)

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
