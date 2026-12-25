"""Pull-mode worker: queue -> gate -> worker -> files and result back, plus the gate's refusals."""

import io
import json
import threading

import pytest

from moon_tune.core import jobqueue
from moon_tune.core.trainer import TrialResult


class FakeTrainer:
    def run(self, config, out, log_path):
        (out / "steps.parquet").write_bytes(b"dyn")
        (out / "checkpoints").mkdir()
        (out / "checkpoints" / "step_end.pt").write_bytes(b"w" * 1000)
        log_path.write_text("training log\n")
        return TrialResult(status="ok", val_bpb=1.23 + config["x"], training_seconds=300.0, wall_seconds=330.0)


def test_round_trip(tmp_path, monkeypatch):
    q = tmp_path / "queue"
    monkeypatch.setenv("MOONTUNE_QUEUE_DIR", str(q))         # the gate runs in a subprocess (like under sshd)
    monkeypatch.setattr(jobqueue, "WORK", tmp_path / "worker")
    qt = jobqueue.QueueTrainer("cma_es_seed0", timeout_s=60, queue=q, poll_s=0.1)
    dyn = tmp_path / "run" / "live" / "trial_0000"
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("res", qt.run({"x": 0.5}, dyn, tmp_path / "run" / "t0.log")))
    t.start()
    assert jobqueue.worker_loop(once=True, link=jobqueue.Link("local"), trainer_factory=lambda j: FakeTrainer()) == 0
    t.join(30)
    res = out["res"]
    assert res.val_bpb == pytest.approx(1.73) and res.training_seconds == 300.0
    assert (dyn / "steps.parquet").read_bytes() == b"dyn"
    assert (dyn / "checkpoints" / "step_end.pt").stat().st_size == 1000
    assert (tmp_path / "run" / "t0.log").read_text() == "training log\n"
    assert not list((q / "claimed").iterdir()) and not list((q / "pending").iterdir())
    assert not (tmp_path / "worker" / "cma_es_seed0" / "trial_0000").exists()   # the worker kept nothing
    assert qt.info()["platform"]


def _gate(cmd, q, data=b""):
    buf = io.BytesIO()
    code = jobqueue.gate(cmd, stdin=io.BytesIO(data), stdout=buf, queue=q)
    return code, buf.getvalue().decode()


def test_gate_refuses(tmp_path):
    q = tmp_path / "q"
    assert _gate("bash -c id", q)[0] == 2
    assert _gate("put-result ../x trial_0", q)[0] == 2
    assert _gate("put-result job trial_0", q)[0] == 4          # not claimed
    assert _gate("next-job 0", q, json.dumps({"hashes": {"x": 1}}).encode())[0] == 3   # different code
    assert _gate("next-job 0", q, json.dumps({"hashes": jobqueue.code_hashes()}).encode()) == (0, "NONE\n")
