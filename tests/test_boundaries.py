"""Exact-boundary cases. The Lean models in lean/Distill prove these edges; without a test at the edge, an
off-by-one in the Python (`>=` to `>`) passes every test. Each case here fails if its comparison is flipped."""
from __future__ import annotations

import signal
from types import SimpleNamespace

from distill.compute.monitoring.proc_watchdog import ProcWatchdog
from distill.compute.verify.gates_paired import verdict
from distill.compute.verify.result import FAIL, NOT_CHECKED, PASS
from distill.infra.early_stopping_callback import EarlyStoppingCallback
from distill.infra.thermal_risk import risk_for_peak
from distill.infra.train_utils import place_on


def _watchdog(temps, procs):
    sent, it = [], iter(temps)
    wd = ProcWatchdog(["llama-server"], 90, 80, reader=lambda: next(it), lister=lambda: dict(procs),
                      sender=lambda pid, sig: sent.append((pid, sig)))
    return wd, sent


def test_pause_happens_at_exactly_pause_at():
    wd, sent = _watchdog([90.0], {10: "llama-server a"})
    wd.tick()
    assert sent == [(10, signal.SIGSTOP)]          # `>=`, not `>`


def test_just_below_pause_at_does_not_pause():
    wd, sent = _watchdog([89.9], {10: "llama-server a"})
    wd.tick()
    assert sent == []


def test_resume_does_not_happen_at_exactly_resume_at():
    wd, sent = _watchdog([95.0, 80.0, 79.9], {10: "llama-server a"})
    wd.tick()
    wd.tick()                                       # exactly 80: still inside the band, stays stopped
    assert sent == [(10, signal.SIGSTOP)] and 10 in wd.stopped
    wd.tick()                                       # 79.9: below, resumes
    assert sent[-1] == (10, signal.SIGCONT)


class _Model:
    def __init__(self, dmap):
        self.hf_device_map, self.moved = dmap, None

    def to(self, device):
        self.moved = device
        return self


def test_place_on_moves_a_single_device_model_even_when_that_device_is_cpu():
    m = _Model({"": "cpu"})                         # one device is not "split across devices": must still be moved
    place_on(m, "mps")
    assert m.moved == "mps"


def test_place_on_skips_only_when_split_and_offloaded():
    m = _Model({"a": 0, "b": "cpu"})
    place_on(m, "cuda")
    assert m.moved is None


def test_thermal_risk_edges():
    assert risk_for_peak(85.0, 100.0) == "medium"   # exactly 85% of the threshold
    assert risk_for_peak(84.9, 100.0) == "low"
    assert risk_for_peak(100.0, 100.0) == "high"    # exactly the threshold
    assert risk_for_peak(99.9, 100.0) == "medium"


def _stop(loss, baseline=1.0, threshold=1.5, step=20):
    cb = EarlyStoppingCallback(check_step=20, divergence_threshold=threshold, baseline_loss=baseline)
    control = SimpleNamespace(should_training_stop=False, should_save=True)
    cb.on_log(None, SimpleNamespace(global_step=step), control, logs={"loss": loss})
    return control.should_training_stop


def test_early_stop_edges():
    assert _stop(1.5) is False                      # exactly baseline * threshold: not diverged
    assert _stop(1.5001) is True
    assert _stop(99.0, step=19) is False            # before check_step never stops
    assert _stop(99.0, step=20) is True             # exactly check_step may stop


def test_interval_verdict_edges():
    assert verdict("g", 0.8, 0.9, 0.8, "d", 0.85).status == PASS          # lo == threshold passes (`>=`)
    assert verdict("g", 0.79, 0.9, 0.8, "d", 0.85).status == NOT_CHECKED  # straddles
    assert verdict("g", 0.5, 0.8, 0.8, "d", 0.6).status == NOT_CHECKED   # hi == threshold: not wholly below
    assert verdict("g", 0.5, 0.79, 0.8, "d", 0.6).status == FAIL
