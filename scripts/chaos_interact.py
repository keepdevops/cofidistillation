"""Randomised UI interaction helpers for chaos_monkey.py."""
from __future__ import annotations

import logging
import random

from playwright.sync_api import Page, Error as PlaywrightError

from chaos_report import RunReport

logger = logging.getLogger("chaos_monkey")

SAFE_SKIP_LABELS = {"Launch", "Stop"}   # buttons that trigger real side effects


def _random_string(rng: random.Random) -> str:
    choices = [
        "",
        " ",
        "a" * 500,
        "\x00\x01\x02",
        "../../etc/passwd",
        "<script>alert(1)</script>",
        rng.choice(["hello", "foo", "bar", "test_model", "Qwen/Qwen2-0.5B"]),
        str(rng.randint(-999999, 999999)),
        "null",
        "None",
        "undefined",
    ]
    return rng.choice(choices)


# Gradio-specific selectors targeting only visible, interactable elements.
# Each entry: (selector, weight) — higher weight = picked more often.
_ELEMENT_SELECTORS: list[tuple[str, int]] = [
    ("input[type='range']",     4),   # sliders — many per tab, easy to fuzz
    ("input[type='number']",    3),   # numeric inputs paired with sliders
    ("input[type='radio']",     3),   # stage / backend / q-bits radios
    ("input[type='checkbox']",  3),   # checkboxes
    ("input[role='listbox']",   3),   # Gradio dropdown text inputs
    ("textarea",                2),   # text areas (Data Prep, Eval, Expert)
    ("button.reset-button",     2),   # ↺ reset-to-default buttons (safe)
    ("button.secondary",        1),   # Refresh buttons (safe)
]

# Buttons whose text exactly matches these are never clicked.
_SKIP_BUTTON_TEXT = {"Launch", "Stop", "Use via API", "Settings"}


def _visible(locator, count: int = 50) -> list:
    """Return all visible instances of a locator (up to count)."""
    out = []
    for el in locator.all()[:count]:
        try:
            if el.is_visible():
                out.append(el)
        except PlaywrightError:
            pass
    return out


def _weighted_pool(page: Page) -> list:
    """Build a pool of (element, selector_name) pairs from visible elements."""
    pool: list = []
    for sel, weight in _ELEMENT_SELECTORS:
        els = _visible(page.locator(sel))
        for el in els:
            pool.extend([(el, sel)] * weight)
    return pool


def _interact_slider(target, rng: random.Random) -> None:
    min_v = float(target.evaluate("el => el.min") or 0)
    max_v = float(target.evaluate("el => el.max") or 100)
    step  = float(target.evaluate("el => el.step") or 1)
    # Mix: random in range, boundary values, and out-of-range attempts
    choices = [
        rng.uniform(min_v, max_v),
        min_v, max_v,
        min_v - step,       # below min
        max_v + step,       # above max
        0, -1,
    ]
    val = rng.choice(choices)
    target.evaluate(
        f"el => {{ el.value = {val}; "
        f"el.dispatchEvent(new Event('input')); "
        f"el.dispatchEvent(new Event('change')); }}"
    )


def _interact_number(target, rng: random.Random) -> None:
    min_v = target.evaluate("el => el.min")
    max_v = target.evaluate("el => el.max")
    fuzz_vals = ["", "-1", "0", "9999999", "1e10", "NaN", "Infinity", "-Infinity",
                 str(rng.randint(-9999, 9999)), "1.234567890123456789"]
    if min_v:
        fuzz_vals += [str(float(min_v) - 1)]
    if max_v:
        fuzz_vals += [str(float(max_v) + 1)]
    target.click(timeout=2000)
    target.evaluate("el => { el.select ? el.select() : el.setSelectionRange(0, el.value.length); }")
    target.type(rng.choice(fuzz_vals), delay=5)
    target.press("Tab")


def _interact_dropdown(target, rng: random.Random, page: Page) -> None:
    """Click a Gradio dropdown input, optionally type a fuzz value."""
    target.click(timeout=2000)
    page.wait_for_timeout(300)
    # If options appeared, randomly pick one or type junk
    options = _visible(page.locator("li[role='option']"), 20)
    if options and rng.random() < 0.6:
        rng.choice(options).click(timeout=2000)
    else:
        target.evaluate("el => { el.select ? el.select() : el.setSelectionRange(0, el.value.length); }")
        target.type(_random_string(rng), delay=5)
        target.press("Escape")


def interact_with_tab(page: Page, tab_name: str, rng: random.Random,
                      report: RunReport, it: int, actions_per_tab: int) -> None:
    """Perform `actions_per_tab` random interactions on the currently visible tab."""
    pool = _weighted_pool(page)
    if not pool:
        return

    for _ in range(actions_per_tab):
        if not pool:
            break
        el, sel = rng.choice(pool)

        try:
            if not el.is_visible():
                continue

            label_text = (el.text_content() or "").strip()
            if label_text in _SKIP_BUTTON_TEXT:
                continue

            if "range" in sel:
                _interact_slider(el, rng)
            elif "number" in sel:
                _interact_number(el, rng)
            elif "radio" in sel or "checkbox" in sel:
                el.click(timeout=2000)
            elif "listbox" in sel:
                _interact_dropdown(el, rng, page)
            elif "textarea" in sel:
                el.click(timeout=2000)
                el.evaluate("e => e.setSelectionRange(0, e.value.length)")
                el.type(_random_string(rng), delay=5)
            else:
                # reset-button / secondary button
                el.click(timeout=2000)

            report.interactions += 1
            logger.debug("[%d] %s  tab=%r  label=%r", it, sel, tab_name, label_text[:40])

        except PlaywrightError as e:
            msg = str(e)
            if "Timeout" not in msg and "detached" not in msg:
                report.add_incident(it, "interaction_error", f"{sel} / {tab_name}: {msg[:200]}")
