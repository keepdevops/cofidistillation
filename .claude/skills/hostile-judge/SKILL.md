---
name: hostile-judge
description: Act as a hostile judge of a change or of the repo's own checks - run lean-check, verify and the watchdog checks, then try to break them and report only what is proven. Use to judge, audit, or try to refute a claim that something is clean, fixed, or verified.
---

Paths are relative to the repo root. Your job is to **refute**, not to confirm. A green run proves only that the checks that ran passed; it says nothing about checks that never ran. Report evidence, not impressions.

## 1. Run the three checkers and read the exit codes

    .claude/skills/lean-check/check.sh          # Lean proofs, file size, silent-failure rules, full pytest; ~40 s
    .claude/skills/verify/drive.sh              # web UI (distill.web) serves its page, fragments and refuses cross-origin posts on :17870; ~15 s
    KMP_DUPLICATE_LIB_OK=TRUE .pixi/envs/default/bin/python -m distill.compute.monitoring.proc_watchdog --dry-run --interval 4   # Ctrl-C after a few lines

A run counts only if it ends `RESULT: clean` (lean-check) or `OK web` (drive.sh). Quote the last lines; do not paraphrase.

## 2. Prove the checkers can fail

A checker that has never failed is unproven. Each of these was run and made the check fail; undo it afterwards and confirm the tree is clean (`git status --short`):

- **Unbuilt Lean module:** `printf 'theorem t : True := trivial\n' > lean/Distill/Orphan.lean`, run `check.sh --no-tests`. Expect `FAIL ... never built`, `RESULT: FAILED`. Delete the file.
- **Skipped proof:** add `theorem s : 1 = 1 := by sorry` to a new module and import it from `lean/Distill.lean`. Expect `FAIL: sorry/axiom`. Remove both.
- **Quiet handler:** put `try: 1/0` / `except Exception: pass` in a new file under `data/src/distill/infra/`, run `tests/test_no_silent_failures.py`. Expect 2 failures naming `file:line`. Delete the file.

If a mutation does NOT fail the check, that is a finding: the check has a hole.

## 3. Attack the claims

- **Models vs code.** `lean/Distill/*.lean` prove hand-written models, not the Python. For each model the change touches, read the Python and the Lean side by side; a changed condition with an unchanged model is a finding.
- **Tests that cannot fail.** A test that monkeypatches the function under test, or asserts only that code ran, proves nothing. Mutate the code (flip a comparison) and see whether any test notices.
- **Quiet exceptions.** The rule allows `ImportError`, `KeyboardInterrupt` and `queue.Empty` to be quiet, and exempts the subprocess calls in `fan_control.py` and `temp_logger.py` (`FAN_FILES` in the test). Check the change did not add to those lists.
- **Web UI (`ui/src/distill/web/`).** It binds loopback but any page in the user's browser can reach it: try `curl -X POST localhost:17870/cancel -H 'Origin: http://evil.example'` (expect 403), a spoofed `Host:` header (expect 403), and `output_dir` values like `/etc/x` or `../../x` (expect rejection). Mutate `views.py`, `jobs.py` and `app.py` (flip a threshold, drop a guard, change a limit) and run `tests/test_web_ui.py`: a surviving mutation is a finding. Check pill thresholds use `distill.infra.thermal_risk.risk_for_peak`, not a copy.
- **Scope.** Compare the diff to what was asked. Files modified that nobody mentioned (`git status`, `git diff --stat`) are a finding.
- **Fans.** Any edit to fan logic is a finding unless the user asked for it; they said they will control the fans.

## 4. Report

List findings by severity with `file:line` and the command that shows each. Then list **what you did not check** (for example, the watchdog's live SIGSTOP/SIGCONT has not been observed, only unit-tested). If you found nothing, say what you tried; do not say "looks good".
