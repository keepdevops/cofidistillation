"""Chaos monkey UI stress tester for the Distillation Launcher Gradio app.

Randomly interacts with the UI: changes dropdowns, sliders, checkboxes,
radios, and text inputs — then reports errors, JS exceptions, and hangs.
Does NOT click Launch/Stop to avoid triggering real training runs.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright, Error as PlaywrightError

logger = logging.getLogger("chaos_monkey")

from chaos_interact import interact_with_tab
from chaos_report import ChaosConfig, RunReport

# ── Main loop ─────────────────────────────────────────────────────────────────

def run_chaos(cfg: ChaosConfig) -> RunReport:
    rng = random.Random(cfg.seed)
    report = RunReport(config=vars(cfg))
    js_errors: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=cfg.headless)
        context = browser.new_context()
        page = context.new_page()

        # Capture JS console errors and page crashes
        page.on("pageerror", lambda exc: js_errors.append(str(exc)))
        page.on("crash", lambda _: report.add_incident(-1, "page_crash", "page crashed"))

        logger.info("Navigating to %s …", cfg.url)
        try:
            page.goto(cfg.url, wait_until="networkidle", timeout=30_000)
        except PlaywrightError as e:
            logger.error("Could not reach %s: %s", cfg.url, e)
            report.add_incident(0, "navigation_error", str(e))
            browser.close()
            return report

        # Discover tab order once
        tab_elements = page.locator("button[role='tab']").all()
        tab_names = [(t, (t.text_content() or "").strip()) for t in tab_elements]
        logger.info("Found %d tabs: %s", len(tab_names),
                    [n for _, n in tab_names])
        logger.info("Running %d iterations (%d actions/tab) …",
                    cfg.iterations, cfg.actions_per_tab)
        t0 = time.monotonic()

        tab_cycle = list(range(len(tab_names)))
        tab_idx = 0

        for i in range(1, cfg.iterations + 1):
            # Drain accumulated JS errors
            while js_errors:
                report.add_incident(i, "js_error", js_errors.pop(0))

            # Cycle through tabs deterministically, with occasional random jump
            if rng.random() < 0.2 and tab_names:
                tab_idx = rng.randrange(len(tab_names))
            else:
                tab_idx = (tab_idx + 1) % len(tab_names) if tab_names else 0

            if tab_names:
                tab_el, tab_name = tab_names[tab_idx]
                try:
                    tab_el.click(timeout=3000)
                    page.wait_for_timeout(int(cfg.tab_pause * 1000))
                except PlaywrightError as e:
                    report.add_incident(i, "tab_click_error", str(e))
                    tab_name = "unknown"
            else:
                tab_name = "unknown"

            interact_with_tab(page, tab_name, rng, report, i, cfg.actions_per_tab)

            delay = rng.uniform(cfg.delay_min, cfg.delay_max)
            time.sleep(delay)

            if i % 10 == 0:
                logger.info("  iteration %d/%d  interactions=%d  incidents=%d",
                            i, cfg.iterations, report.interactions, len(report.incidents))

        report.elapsed_seconds = time.monotonic() - t0
        browser.close()

    return report


# ── CLI ────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Chaos monkey for the Distillation Launcher UI")
    p.add_argument("--url", default="http://127.0.0.1:7860", help="Gradio app URL")
    p.add_argument("--iterations", type=int, default=50, help="Number of random interactions")
    p.add_argument("--delay-min", type=float, default=0.2, help="Min delay between actions (s)")
    p.add_argument("--delay-max", type=float, default=1.0, help="Max delay between actions (s)")
    p.add_argument("--seed", type=int, default=None, help="RNG seed for reproducibility")
    p.add_argument("--report", default="chaos_report.json", help="Output report path")
    p.add_argument("--headless", action="store_true", help="Run browser headlessly")
    p.add_argument("--tab-pause", type=float, default=0.5, help="Seconds to wait after tab switch")
    p.add_argument("--actions-per-tab", type=int, default=5, help="Interactions per tab visit")
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    cfg = ChaosConfig(
        url=args.url,
        iterations=args.iterations,
        delay_min=args.delay_min,
        delay_max=args.delay_max,
        seed=args.seed,
        report_path=args.report,
        headless=args.headless,
        tab_pause=args.tab_pause,
        actions_per_tab=args.actions_per_tab,
    )

    report = run_chaos(cfg)
    report_dict = report.to_dict()

    out = Path(cfg.report_path)
    out.write_text(json.dumps(report_dict, indent=2))
    logger.info("Report written to %s", out)

    # Print summary
    s = report_dict["summary"]
    print(f"\n{'='*50}")
    print(f"  Iterations:   {cfg.iterations}")
    print(f"  Interactions: {report.interactions}")
    print(f"  Incidents:    {s['total_incidents']}")
    if s["by_kind"]:
        for kind, count in s["by_kind"].items():
            print(f"    {kind}: {count}")
    print(f"  Elapsed:      {report.elapsed_seconds:.1f}s")
    print(f"{'='*50}\n")

    sys.exit(1 if report.incidents else 0)


if __name__ == "__main__":
    main()
