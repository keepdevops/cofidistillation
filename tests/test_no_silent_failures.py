"""Every `except` in the three packages must log at warning level or above, or re-raise, and the log must say what failed (the exception, or exc_info). Bare `except:` and `except BaseException` must re-raise.

A handler that only passes, returns or continues hides the failure from everyone,
including whoever is debugging it later; a debug or info line is invisible at the
default log level. Two kinds of handler are not failures and are treated differently:
a missing optional dependency (`ImportError`, `ModuleNotFoundError`) and Ctrl-C
(`KeyboardInterrupt`) may log at any level, and `queue.Empty` ends a non-blocking drain and needs no log at all.
In polling loops use `warn_once` (distill.infra.log_once): a warning the first time, debug afterwards.
"""
from __future__ import annotations

import ast
import re

from _sources import ROOT, source_files


LOUD = {"warning", "warn", "error", "exception", "critical"}
ANY_LEVEL = LOUD | {"debug", "info"}
EXPECTED = {"ImportError", "ModuleNotFoundError", "KeyboardInterrupt"}


NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
LOGGER_NAME = re.compile(r"^(self\.)?_?(logger|log|logging)$", re.IGNORECASE)


def _body_nodes(handler: ast.ExceptHandler):
    """Nodes that run when the handler runs: not those inside a nested def/lambda/class, which may never be called."""
    stack = list(handler.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, NESTED):
            stack.extend(ast.iter_child_nodes(node))


def _is_logger(receiver: ast.expr) -> bool:
    """A real logger: `logger`, `LOG`, `log`, `self.logger`, `logging`, or `logging.getLogger(...)`.
    Matching on the substring "log" accepted `dialog.warning(...)` and `catalog.error(...)`."""
    text = ast.unparse(receiver)
    return bool(LOGGER_NAME.match(text)) or text.endswith("logging.getLogger(__name__)") or text.startswith("logging.getLogger(")


def _caught(handler: ast.ExceptHandler) -> set[str]:
    if handler.type is None:
        return {"BaseException"}
    return {ast.unparse(n) for n in ast.walk(handler.type) if isinstance(n, (ast.Name, ast.Attribute))}


def _handled(handler: ast.ExceptHandler) -> bool:
    caught = _caught(handler)
    if caught == {"queue.Empty", "queue"}:
        return True
    levels = ANY_LEVEL if caught & EXPECTED else LOUD
    for node in _body_nodes(handler):
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in levels and _is_logger(node.func.value):
                return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "warn_once":
            return True
    return False


def _drops_cause(handler: ast.ExceptHandler) -> bool:
    """A handler that logs but never mentions the exception (no `as e` use, exc_info, or .exception)."""
    if _caught(handler) & (EXPECTED | {"queue.Empty", "Empty", "queue"}):
        return False
    nodes = list(_body_nodes(handler))
    if any(isinstance(n, ast.Raise) for n in nodes):
        return False
    if handler.name and any(isinstance(n, ast.Name) and n.id == handler.name for n in nodes):
        return False
    return not any((isinstance(n, ast.keyword) and n.arg == "exc_info")
                   or (isinstance(n, ast.Attribute) and n.attr == "exception") for n in nodes)


def _bare_catch_all(handler: ast.ExceptHandler) -> bool:
    """`except:` / `except BaseException:` that does not re-raise also eats SystemExit and Ctrl-C."""
    broad = handler.type is None or ast.unparse(handler.type) == "BaseException"
    return broad and not any(isinstance(n, ast.Raise) for n in _body_nodes(handler))


def _suppress_names(tree: ast.AST) -> set[str]:
    names = {"suppress"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "contextlib":
            names |= {a.asname or a.name for a in node.names if a.name == "suppress"}
    return names


def _silent_handlers() -> list[str]:
    found = []
    for _, path in source_files():
        tree = ast.parse(path.read_text())
        suppress = _suppress_names(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and not _handled(node):
                found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
            if isinstance(node, ast.With):
                for item in node.items:
                    call = item.context_expr
                    if isinstance(call, ast.Call) and ast.unparse(call.func).split(".")[-1] in suppress:
                        found.append(f"{path.relative_to(ROOT)}:{node.lineno} (suppress)")
    return found


def test_no_handler_swallows_errors_silently():
    silent = _silent_handlers()
    assert not silent, "except blocks that neither log nor re-raise:\n  " + "\n  ".join(silent)


def _handler(src: str) -> ast.ExceptHandler:
    return next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ExceptHandler))


def test_guard_rejects_quiet_handlers_and_accepts_loud_ones():
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    pass"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    logger.debug('x')"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    other.info('x')"))
    assert _handled(_handler("try:\n    x()\nexcept Exception:\n    logger.warning('x')"))
    assert _handled(_handler("try:\n    x()\nexcept Exception:\n    raise"))
    assert _handled(_handler("try:\n    x()\nexcept ImportError:\n    logger.info('x')"))
    assert _handled(_handler("try:\n    x()\nexcept queue.Empty:\n    pass"))
    assert not _handled(_handler("try:\n    x()\nexcept Empty:\n    pass"))
    assert _handled(_handler("try:\n    x()\nexcept OSError:\n    warn_once(logger, 'k', 'x')"))


def _handlers():
    for _, path in source_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ExceptHandler):
                yield f"{path.relative_to(ROOT)}:{node.lineno}", node


def test_handlers_say_what_failed():
    lost = [where for where, h in _handlers() if _drops_cause(h)]
    assert not lost, "except blocks that log but drop the exception (use `as exc` and log it, or exc_info=True):\n  " + "\n  ".join(lost)


def test_no_bare_catch_all_without_reraise():
    bad = [where for where, h in _handlers() if _bare_catch_all(h)]
    assert not bad, "bare `except:` / `except BaseException` that swallows SystemExit and Ctrl-C:\n  " + "\n  ".join(bad)


def test_new_rules_reject_the_bad_shapes():
    assert _drops_cause(_handler("try:\n    x()\nexcept OSError:\n    logger.error('failed')"))
    assert not _drops_cause(_handler("try:\n    x()\nexcept OSError as e:\n    logger.error('failed: %s', e)"))
    assert not _drops_cause(_handler("try:\n    x()\nexcept OSError:\n    logger.error('failed', exc_info=True)"))
    assert not _drops_cause(_handler("try:\n    x()\nexcept ImportError:\n    logger.info('no dep')"))
    assert _bare_catch_all(_handler("try:\n    x()\nexcept:\n    logger.error('x')"))
    assert _bare_catch_all(_handler("try:\n    x()\nexcept BaseException as e:\n    logger.error('x', e)"))
    assert not _bare_catch_all(_handler("try:\n    x()\nexcept BaseException:\n    cleanup()\n    raise"))


# Fan control talks to Macs Fan Control, whose CLI/exit codes are not relied on; the owner drives the fans by hand.
FAN_FILES = {"fan_control.py", "temp_logger.py", "dashboard_thermal.py"}


SUBPROCESS_CALLS = {"subprocess.run", "subprocess.call", "os.system"}


def _discarded_subprocess(tree: ast.AST) -> list[int]:
    """Lines where a subprocess result is dropped:
    - `subprocess.run(...)` without `check=`, `subprocess.call(...)`, `os.system(...)` used as a statement (exit code lost),
      including `from subprocess import run` and aliases;
    - `subprocess.Popen(...)` used as a statement outside any `try`: a background launch is fine only when a failure to
      start (OSError) can be caught and logged."""
    imported = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module in ("subprocess", "os"):
            for a in n.names:
                imported[a.asname or a.name] = f"{n.module}.{a.name}"
    parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}

    def in_try(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.Try):
                return True
        return False

    bad = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)):
            continue
        name = ast.unparse(n.value.func)
        name = imported.get(name, name)
        if name in SUBPROCESS_CALLS and not any(k.arg == "check" for k in n.value.keywords):
            bad.append(n.lineno)
        elif name == "subprocess.Popen" and not in_try(n):
            bad.append(n.lineno)
    return bad


def test_subprocess_exit_codes_are_not_discarded():
    bad = [f"{path.relative_to(ROOT)}:{line}" for _, path in source_files() if path.name not in FAN_FILES
           for line in _discarded_subprocess(ast.parse(path.read_text()))]
    assert not bad, "subprocess result dropped (add check=True, or keep and test the returncode):\n  " + "\n  ".join(bad)


def test_subprocess_rule_shapes():
    assert _discarded_subprocess(ast.parse("subprocess.run(['x'])"))
    assert not _discarded_subprocess(ast.parse("subprocess.run(['x'], check=True)"))
    assert not _discarded_subprocess(ast.parse("r = subprocess.run(['x'])"))
    assert _discarded_subprocess(ast.parse("os.system('x')"))
    assert _discarded_subprocess(ast.parse("subprocess.call(['x'])"))
    assert _discarded_subprocess(ast.parse("from subprocess import run\nrun(['x'])"))
    assert _discarded_subprocess(ast.parse("from subprocess import run as r\nr(['x'])"))
    assert _discarded_subprocess(ast.parse("subprocess.Popen(['x'])"))
    assert not _discarded_subprocess(ast.parse("try:\n    subprocess.Popen(['x'])\nexcept OSError as e:\n    logger.error('x %s', e)"))


def test_logger_must_be_a_logger_and_reachable():
    assert not _handled(_handler("try:\n    x()\nexcept Exception as e:\n    dialog.warning('x', e)"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception as e:\n    catalog.error('x', e)"))
    assert _handled(_handler("try:\n    x()\nexcept Exception as e:\n    self.logger.warning('x', e)"))
    assert _handled(_handler("try:\n    x()\nexcept Exception as e:\n    LOG.error('x', e)"))
    assert _handled(_handler("try:\n    x()\nexcept Exception as e:\n    logging.getLogger(__name__).error('x', e)"))
    # a log call (or raise) inside a nested def/lambda never runs with the handler
    assert not _handled(_handler("try:\n    x()\nexcept Exception as e:\n    def later():\n        logger.error('x', e)"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception as e:\n    cb = lambda: logger.error('x', e)"))
    assert not _handled(_handler("try:\n    x()\nexcept Exception:\n    def later():\n        raise"))
