import signal

import pytest

from distill.compute.monitoring.proc_watchdog import ProcWatchdog, find_targets


def make(temps, procs, **kw):
    sent = []
    it = iter(temps)
    wd = ProcWatchdog(["llama-server"], 90, 80, reader=lambda: next(it), lister=lambda: dict(procs),
                      sender=lambda pid, sig: sent.append((pid, sig)), **kw)
    return wd, sent


def test_find_targets_excludes_self_and_watchdog():
    procs = {1: "llama-server -m x", 2: "python -m proc_watchdog --pattern llama-server", 3: "vim", 4: "llama-server b"}
    assert set(find_targets(("llama-server",), procs, {4})) == {1}


def test_pause_then_resume_with_hysteresis():
    wd, sent = make([91, 85, 79], {10: "llama-server a"})
    wd.tick()
    assert sent == [(10, signal.SIGSTOP)]
    wd.tick()  # 85: between thresholds, stay stopped
    assert sent == [(10, signal.SIGSTOP)]
    wd.tick()
    assert sent[-1] == (10, signal.SIGCONT) and not wd.stopped


def test_no_resume_if_pid_reused():
    procs = {10: "llama-server a"}
    wd, sent = make([95, 70], procs)
    wd.tick()
    procs[10] = "something else"
    wd.tick()
    assert sent == [(10, signal.SIGSTOP)] and not wd.stopped


def test_read_failure_is_logged_not_fatal(caplog):
    def boom():
        raise KeyError("gpu_temp")
    wd = ProcWatchdog(["x"], 90, 80, reader=boom, lister=dict)
    wd.tick()
    assert "temperature read failed" in caplog.text


def test_bad_thresholds():
    with pytest.raises(ValueError):
        ProcWatchdog(["x"], 80, 90)


def test_resume_retries_when_sigcont_fails():
    procs = {10: "llama-server a"}
    sent, fail = [], [False]

    def sender(pid, sig):
        if sig == signal.SIGCONT and fail[0]:
            raise PermissionError("nope")
        sent.append((pid, sig))
    it = iter([95, 70, 70])
    wd = ProcWatchdog(["llama-server"], 90, 80, reader=lambda: next(it), lister=lambda: dict(procs), sender=sender)
    wd.tick()
    fail[0] = True
    wd.tick()
    assert 10 in wd.stopped  # still tracked after the failed SIGCONT
    fail[0] = False
    wd.tick()
    assert sent[-1] == (10, signal.SIGCONT) and not wd.stopped


def test_ps_failure_does_not_escape_and_resume_is_blind(caplog):
    import subprocess
    ok = [True]

    def lister():
        if not ok[0]:
            raise subprocess.CalledProcessError(1, "ps")
        return {10: "llama-server a"}
    sent = []
    it = iter([95, 95, 70])
    wd = ProcWatchdog(["llama-server"], 90, 80, reader=lambda: next(it), lister=lister,
                      sender=lambda pid, sig: sent.append((pid, sig)))
    wd.tick()
    ok[0] = False
    wd.tick()  # pause with failing ps: must not raise
    wd.tick()  # resume with failing ps: SIGCONT anyway
    assert sent[-1] == (10, signal.SIGCONT) and not wd.stopped
    assert "process listing failed" in caplog.text


def test_matching_is_anchored():
    procs = {
        1: "/opt/llama/build/bin/llama-server -m x.gguf",
        2: "tail -f llama-server.log",
        3: "vim llama-server.cpp",
        4: "tmux new -s w llama-server --port 1",
        5: "/usr/bin/python3 -m distill.compute.training.backends.mlx --x",
        6: "pixi run python -m distill.compute.training --x",
        7: "bash -c python -m distill.compute.training",
        8: "python -m distill.compute.trainingfoo",
    }
    got = find_targets(("llama-server", "distill.compute.training"), procs, set())
    assert set(got) == {1, 5}


def test_read_failures_while_stopped_fail_safe_resume():
    procs = {10: "llama-server a"}
    sent = []
    temps = iter([95])

    def reader():
        try:
            return next(temps)
        except StopIteration:
            raise ValueError("mactop down")
    wd = ProcWatchdog(["llama-server"], 90, 80, reader=reader, lister=lambda: dict(procs),
                      sender=lambda pid, sig: sent.append((pid, sig)), max_read_failures=3)
    wd.tick()
    wd.tick()
    wd.tick()
    assert wd.stopped  # 2 failures: still waiting
    wd.tick()
    assert sent[-1] == (10, signal.SIGCONT) and not wd.stopped
