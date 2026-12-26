"""Watchdog for memory-spilled trials (M22)."""
import json

from moon_tune.core.trainer import StallWatch


def _write(p, rows):
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_normal_trial_never_stopped(tmp_path):
    f = tmp_path / "steps.jsonl"
    w = StallWatch(f, t0=0.0)
    assert w.check(now=60.0) is None                          # compiling, no step yet
    rows = [{"step": 0, "dt": 11.0, "progress": 0.0}]
    for s in range(1, 291):
        rows.append({"step": s, "dt": 1.05, "progress": s / 291})
        if s % 50 == 0:
            _write(f, rows)
            assert w.check(now=70.0 + s * 1.05) is None
    _write(f, rows)
    assert w.check(now=380.0) is None
    assert w.check(now=380.0 + 300) is None                   # evaluation after the last step: allowed up to 600 s


def test_slow_step_stopped(tmp_path):
    f = tmp_path / "steps.jsonl"
    _write(f, [{"step": 0, "dt": 11.0, "progress": 0.0}, {"step": 1, "dt": 589.0, "progress": 0.0}])
    msg = StallWatch(f, t0=0.0).check(now=650.0)
    assert msg and "step 1 took 589 s" in msg


def test_silent_step_stopped(tmp_path):
    f = tmp_path / "steps.jsonl"
    _write(f, [{"step": 0, "dt": 11.0, "progress": 0.0}])
    w = StallWatch(f, t0=0.0)
    assert w.check(now=40.0) is None
    assert "no new step" in w.check(now=40.0 + 121)


def test_no_first_step_stopped(tmp_path):
    w = StallWatch(tmp_path / "steps.jsonl", t0=0.0)
    assert w.check(now=500.0) is None
    assert "no training step" in w.check(now=601.0)
