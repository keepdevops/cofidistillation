"""The thin web UI: form validation, command building, the job lifecycle with a fake child process, and every route."""
from __future__ import annotations

import sys
import time

import pytest
from fastapi.testclient import TestClient

from distill.web import jobs as J
from distill.web.app import create_app


def _client(**kw) -> TestClient:
    return TestClient(create_app(**kw), base_url="http://localhost")


def test_form_rejects_bad_values_and_injection():
    for bad in ({"epochs": "0"}, {"epochs": "abc"}, {"backend": "rm -rf"}, {"dataset": "a b; ls"},
                {"output_dir": "--evil"}, {"learning_rate": "-1"}, {"max_samples": "0"}):
        form, reason = J.parse_form(bad)
        assert form is None and reason, bad


def test_command_is_a_list_with_only_validated_values(tmp_path):
    form, _ = J.parse_form({"backend": "mlx", "dataset": "tatsu-lab/alpaca", "max_samples": "32", "epochs": "1",
                            "output_dir": str(tmp_path), "offline": "on", "export": "none"})
    cmd = J.build_command(form)
    assert cmd[0] == sys.executable and cmd[1:3] == ["-m", "distill.run_distillation_agent"]
    assert cmd[cmd.index("--max_samples") + 1] == "32" and "--offline" in cmd
    assert cmd[cmd.index("--output_dir") + 1] == str(tmp_path)
    assert "--output_dir" not in J.build_command(J.RunForm())


def _fake_agent(monkeypatch, code: str):
    monkeypatch.setattr(J, "build_command", lambda f: [sys.executable, "-c", code])


def _wait(jm, timeout=10):
    end = time.time() + timeout
    while jm.running() and time.time() < end:
        time.sleep(0.05)
    time.sleep(0.1)


def test_job_collects_log_loss_and_exit_code(monkeypatch):
    _fake_agent(monkeypatch, "for i in (1,2,3): print(f'step={i} loss={1/i}', flush=True)")
    jm = J.JobManager()
    assert jm.start(J.RunForm()) == ""
    _wait(jm)
    s = jm.snapshot()
    assert s["exit"] == 0 and not s["running"]
    assert [st for st, _ in s["series"]] == [1, 2, 3] and s["series"][2][1] == pytest.approx(1 / 3)
    assert any("exit code 0" in line for line in s["log"])


def test_second_start_is_refused_and_cancel_stops_the_run(monkeypatch):
    _fake_agent(monkeypatch, "import time; print('up', flush=True); time.sleep(60)")
    jm = J.JobManager()
    assert jm.start(J.RunForm()) == ""
    assert "already in progress" in jm.start(J.RunForm())
    assert jm.cancel() == ""
    _wait(jm)
    assert not jm.running() and jm.snapshot()["exit"] not in (None, 0)
    assert jm.cancel() == "nothing is running"


def test_a_failing_run_is_reported_not_hidden(monkeypatch):
    _fake_agent(monkeypatch, "import sys; print('boom'); sys.exit(3)")
    jm = J.JobManager()
    jm.start(J.RunForm())
    _wait(jm)
    assert jm.snapshot()["exit"] == 3


def test_routes(monkeypatch, tmp_path):
    _fake_agent(monkeypatch, "print('step=1 loss=2.0'); print('<script>x</script>')")
    snap = {"available": True, "cpu_temp": 50.0, "gpu_temp": 91.0, "soc_temp": 40.0, "total_power": 12.0, "error": ""}
    monkeypatch.chdir(tmp_path)
    c = _client(thermal_reader=lambda: snap)
    page = c.get("/").text
    assert 'hx-post="/run"' in page and "/static/htmx.min.js" in page
    assert c.get("/static/htmx.min.js").status_code == 200 and c.get("/static/web.css").status_code == 200
    assert "pill bad" in c.get("/thermal").text                       # 91 degrees is hot
    assert "No run yet" in c.get("/job").text
    assert "Not started" in c.post("/run", data={"epochs": "0"}).text   # bad input is shown, not swallowed
    assert "Started" in c.post("/run", data={"epochs": "1"}).text
    time.sleep(1.5)
    body = c.get("/job").text
    assert "&lt;script&gt;x&lt;/script&gt;" in body and "<script>x</script>" not in body   # log output is escaped
    assert "No runs logged" in c.get("/experiments").text
    assert "nothing is running" in c.post("/cancel").text


def test_model_pair_is_validated_and_reaches_the_run_as_env():
    for bad in ({"teacher": "evil/model"}, {"student": "x; rm -rf /"}):
        form, reason = J.parse_form(bad)
        assert form is None and "unknown" in reason, bad
    form, _ = J.parse_form({"teacher": "Qwen/Qwen2-7B-Instruct", "student": "HuggingFaceTB/SmolLM2-360M-Instruct"})
    env = J.build_env(form)
    assert env["DISTILL_OPEN_TEACHER"] == "Qwen/Qwen2-7B-Instruct" and env["DISTILL_OPEN_STUDENT"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
    d = J.build_env(J.RunForm())
    assert d["DISTILL_OPEN_TEACHER"] == J.cfg.models.open_teacher


def test_page_offers_the_models():
    page = _client(thermal_reader=lambda: {}).get("/").text
    assert 'name="teacher"' in page and "Qwen/Qwen2-7B-Instruct" in page and 'name="student"' in page


def test_loss_chart_draws_from_two_points_and_stays_in_its_box():
    from distill.web import views
    assert "waiting for data" in views.sparkline([(10, 0.36)])
    svg = views.sparkline([(10, 0.9), (20, 0.5), (30, 0.1)])
    pts = [tuple(map(float, p.split(","))) for p in svg.split('points="')[1].split('"')[0].split()]
    assert pts[0][0] == 0.0 and pts[-1][0] == 100.0                      # spans the full width
    assert pts[0][1] < pts[-1][1] and all(2.0 <= y <= 42.0 for _, y in pts)   # falling loss goes down the page


def test_dataset_suggestions_are_local_first_deduped_and_the_field_stays_free_text(tmp_path):
    (tmp_path / "acme__my-data").mkdir()
    (tmp_path / "acme___my-data").mkdir()          # the lower-cased HF cache copy: not an id
    (tmp_path / "glue").mkdir()                            # no org: not suggested
    (tmp_path / "notes.txt").write_text("x")
    got = J.dataset_choices(tmp_path)
    assert got[0] == J.cfg.models.default_dataset and "acme/my-data" in got
    assert got.index("acme/my-data") < got.index("HuggingFaceH4/no_robots")      # local before the known list
    assert len(got) == len(set(got))
    extra = [g for g in got if g not in J.KNOWN_DATASETS and g != J.cfg.models.default_dataset]
    assert extra == ["acme/my-data"]                # nothing from the ___ copy, glue or notes.txt
    assert J.dataset_choices(tmp_path / "missing")[0] == J.cfg.models.default_dataset    # no cache folder is fine
    page = _client(thermal_reader=lambda: {}).get("/").text
    assert 'list="datasets"' in page and '<option value="HuggingFaceH4/no_robots">' in page
    form, _ = J.parse_form({"dataset": "my-org/not-in-the-list"})
    assert form is not None and form.dataset == "my-org/not-in-the-list"                 # still accepts any valid id


# ── findings from the hostile judge ──────────────────────────────────────────────────────────────────────────

def test_cross_origin_and_spoofed_host_are_refused():
    c = _client(thermal_reader=lambda: {})
    evil = c.post("/cancel", headers={"Origin": "http://evil.example"})
    assert evil.status_code == 403 and "cross-origin" in evil.text
    assert c.post("/run", data={"epochs": "1"}, headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.get("/", headers={"Host": "evil.example:7870"}).status_code == 403           # DNS rebinding
    other_port = c.post("/cancel", headers={"Origin": "http://localhost:9999"})            # another local app, same hostname
    assert other_port.status_code == 403 and c.post("/cancel", headers={"Host": "localhost:7870", "Origin": "http://localhost:7870"}).status_code == 200
    assert c.post("/cancel", headers={"Origin": "http://localhost"}).status_code == 200    # same origin
    assert c.post("/cancel").status_code == 200                                            # curl sends no Origin
    assert c.get("/", headers={"Host": "127.0.0.1:7870"}).status_code == 200
    assert c.get("/", headers={"Host": "[::1]:7870"}).status_code == 200
    assert c.get("/", headers={"Host": "127.0.0.2:7870"}).status_code == 200              # all of 127.0.0.0/8 is loopback
    assert c.get("/", headers={"Host": "192.168.1.5:7870"}).status_code == 403            # a LAN address is not
    assert c.get("/", headers={"Host": "localhost.evil.example:7870"}).status_code == 403


def test_non_loopback_bind_skips_the_host_check_but_not_the_origin_check():
    c = TestClient(create_app(loopback_only=False), base_url="http://lab-mac.local:7870")
    assert c.get("/").status_code == 200
    assert c.post("/cancel", headers={"Origin": "http://lab-mac.local:7870"}).status_code == 200
    assert c.post("/cancel", headers={"Origin": "http://evil.example"}).status_code == 403


def test_output_folder_must_stay_inside_the_project_or_temp(tmp_path):
    for bad in ("../../../../etc/x", "/etc/cron.d/x", "/Users/someone/else", "runs/../../outside"):
        form, reason = J.parse_form({"output_dir": bad})
        assert form is None and "inside the project" in reason, bad
    link = tmp_path / "link"
    link.symlink_to("/etc")
    assert J.parse_form({"output_dir": str(link / "x")})[0] is None                       # a symlink out is resolved first
    ok, _ = J.parse_form({"output_dir": str(tmp_path / "run")})
    assert ok is not None and ok.output_dir == str((tmp_path / "run").resolve())
    rel, _ = J.parse_form({"output_dir": "runs/mine"})
    assert rel.output_dir == str((J.project_dir() / "runs" / "mine").resolve())


def test_temperature_pill_uses_the_shared_risk_rule():
    from distill.infra.thermal_risk import risk_for_peak
    from distill.web import views
    cls = {"low": "ok", "medium": "warn", "high": "bad"}
    for peak in (71.0, 72.2, 72.25, 84.9, 85.0, 99.0):
        snap = {"available": True, "cpu_temp": peak, "gpu_temp": 30.0, "soc_temp": 30.0, "total_power": 1.0}
        assert f'pill {cls[risk_for_peak(peak)]}"' in views.thermal(snap), peak
    assert 'pill ok"' in views.thermal({"available": True, "cpu_temp": 71.0, "gpu_temp": 1, "soc_temp": 1, "total_power": 1})
    assert 'pill warn"' in views.thermal({"available": True, "cpu_temp": 72.25, "gpu_temp": 1, "soc_temp": 1, "total_power": 1})


def test_job_view_shows_only_the_last_120_log_lines():
    from distill.web import views
    html = views.job({"started": True, "running": True, "exit": None, "series": [], "cmd": [],
                      "log": [f"line{i:03d}" for i in range(200)]})
    assert "line199" in html and "line080" in html and "line079" not in html


def test_experiments_list_is_newest_first_and_limited_to_15(monkeypatch, tmp_path):
    import json
    monkeypatch.chdir(tmp_path)
    from distill.infra.artifacts import EXPERIMENT_LOG_FILE
    rows = [{"timestamp": f"2026-01-{d:02d}T00:00", "config": {"backend": "mlx", "student": f"s{d:02d}"}} for d in range(1, 21)]
    (tmp_path / EXPERIMENT_LOG_FILE).write_text("\n".join(json.dumps(r) for r in rows))
    html = _client(thermal_reader=lambda: {}).get("/experiments").text
    assert html.count("<tr><td>") == 15
    assert html.index("s20") < html.index("s06") and "s05" not in html                     # newest first, oldest dropped


def test_thermal_is_read_at_most_once_per_ttl(monkeypatch):
    import distill.compute.monitoring.thermal_structured as ts
    from distill.web import app as A
    calls = []

    class Snap:
        def to_dict(self):
            return {"available": True, "cpu_temp": 40.0, "gpu_temp": 40.0, "soc_temp": 40.0, "total_power": 5.0}
    monkeypatch.setattr(ts, "read_thermals", lambda: calls.append(1) or Snap())
    c = _client()
    c.get("/thermal"), c.get("/thermal"), c.get("/thermal")
    assert len(calls) == 1                                                                 # three polls, one mactop call
    monkeypatch.setattr(A, "THERMAL_TTL_S", -1.0)
    c.get("/thermal")
    assert len(calls) == 2                                                                 # an expired cache reads again


def test_every_numeric_field_has_its_edge_pinned():
    ok = {"epochs": "100", "lora_r": "256", "max_samples": "1000000", "learning_rate": "1.0"}
    assert J.parse_form(ok)[0] is not None
    for k, v in (("epochs", "101"), ("lora_r", "257"), ("max_samples", "1000001"), ("learning_rate", "1.0001"),
                 ("lora_r", "0"), ("learning_rate", "0")):
        assert J.parse_form({**ok, k: v})[0] is None, (k, v)


def test_export_choice_reaches_the_command_and_cancel_sends_sigterm(monkeypatch, tmp_path):
    for exp in ("gguf", "all", "none"):
        f, _ = J.parse_form({"export": exp})
        cmd = J.build_command(f)
        assert cmd[cmd.index("--export") + 1] == exp
    marker = tmp_path / "got-term"
    code = ("import signal, sys, time, pathlib\n"
            f"signal.signal(signal.SIGTERM, lambda *a: (pathlib.Path({str(marker)!r}).write_text('term'), sys.exit(7)))\n"
            "print('ready', flush=True)\ntime.sleep(60)")
    monkeypatch.setattr(J, "build_command", lambda f: [sys.executable, "-c", code])
    jm = J.JobManager()
    jm.start(J.RunForm())
    for _ in range(100):
        if "ready" in "".join(jm.snapshot()["log"]):
            break
        time.sleep(0.05)
    assert jm.cancel() == ""
    _wait(jm)
    assert marker.read_text() == "term" and jm.snapshot()["exit"] == 7                     # SIGTERM, so the child could clean up
