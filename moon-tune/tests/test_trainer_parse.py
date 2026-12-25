from moon_tune.core.trainer import parse_output

SUMMARY = """step 00100 (33.3%) | loss: 3.4 | tok/sec: 412,345 | epoch: 1
---
val_bpb:          1.157600
training_seconds: 300.4
total_seconds:    380.0
peak_vram_mb:     19456.0
num_steps:        584
"""


def test_ok():
    r = parse_output(SUMMARY, 0, 400.0)
    assert r.ok and r.val_bpb == 1.1576 and r.num_steps == 584 and r.peak_vram_gb == 19.0
    assert r.tok_per_sec == 412345 and r.budget_cost == 300.4


def test_oom_costs_wall_time():
    r = parse_output("torch.OutOfMemoryError: CUDA out of memory", 1, 42.0)
    assert r.status == "oom" and r.val_bpb is None and r.budget_cost == 42.0


def test_diverged():
    r = parse_output("step 00012 | loss: nan\nFAIL\n", 1, 60.0)
    assert r.status == "diverged"


def test_crash_and_timeout():
    assert parse_output("Traceback ...\nValueError: x", 1, 5.0).status == "crash"
    assert parse_output("", -1, 900.0, timed_out=True).status == "timeout"
