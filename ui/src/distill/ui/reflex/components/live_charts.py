"""Real-time chart components for the Reflex UI.

When Reflex is installed: returns rx.Component trees backed by AppState.
When not installed: returns Plotly figures (used by Gradio mode).

Both paths share the same data model from AppState / LiveMonitor.
"""
from __future__ import annotations

import logging
from typing import Any
from distill.ui.tokens import (
    COLOR_CYAN_500, COLOR_PANEL, COLOR_PRIMARY, COLOR_SUCCESS, COLOR_SURFACE, COLOR_TEXT_MUTED,
    COLOR_WARNING,
)

logger = logging.getLogger(__name__)

try:
    import reflex as rx  # type: ignore[import]
    _HAS_REFLEX = True
except ImportError as exc:
    logger.info("<module>: optional import unavailable: %s", exc)
    _HAS_REFLEX = False


if _HAS_REFLEX:
    from distill.ui.reflex.state.app_state import AppState

    def loss_chart_reflex() -> rx.Component:
        """Reactive loss chart using Recharts (bundled with Reflex)."""
        return rx.recharts.line_chart(
            rx.recharts.line(
                data_key="loss",
                stroke=COLOR_PRIMARY,
                stroke_width=2,
                dot=False,
            ),
            rx.recharts.x_axis(data_key="step", label="Step"),
            rx.recharts.y_axis(label="Loss"),
            rx.recharts.cartesian_grid(stroke_dasharray="3 3", stroke=COLOR_PANEL),
            rx.recharts.tooltip(
                content_style={"background": COLOR_SURFACE, "border": f"1px solid {COLOR_PANEL}"},
            ),
            data=rx.Var.create(
                [{"step": s, "loss": l}
                 for s, l in zip(AppState.loss_steps, AppState.loss_values)]
            ),
            width="100%",
            height=260,
        )

    def hardware_gauge_reflex(
        label: str,
        value: rx.Var,
        unit: str = "",
        color: str = COLOR_PRIMARY,
    ) -> rx.Component:
        """A single reactive metric card."""
        return rx.box(
            rx.vstack(
                rx.text(rx.Var.create(value), font_size="1.6rem",
                        font_weight="800", color=color),
                rx.text(unit, font_size="0.7rem", color=COLOR_TEXT_MUTED),
                rx.text(label, font_size="0.7rem", color=COLOR_TEXT_MUTED,
                        text_transform="uppercase", letter_spacing="0.08em"),
                spacing="0",
                align="center",
            ),
            background=COLOR_PANEL,
            border_radius="0.5rem",
            padding="0.75rem 1rem",
            min_width="140px",
            text_align="center",
        )

    def thermal_row_reflex() -> rx.Component:
        """Row of reactive hardware metric cards."""
        return rx.hstack(
            hardware_gauge_reflex("CPU", AppState.cpu_temp, "°C", COLOR_WARNING),
            hardware_gauge_reflex("GPU", AppState.gpu_temp, "°C", COLOR_PRIMARY),
            hardware_gauge_reflex("Power", AppState.total_power, "W", COLOR_SUCCESS),
            hardware_gauge_reflex("RAM", AppState.ram_used_gb, "GB", COLOR_CYAN_500),
            spacing="3",
            wrap="wrap",
        )

else:

    def loss_chart_reflex() -> Any:  # type: ignore[misc]
        """Return a Plotly figure of the current loss series (Gradio mode)."""
        try:
            from distill.ui.monitoring.live_monitor import get_monitor
            from distill.ui.components.loss_charts import loss_figure
            from distill.compute.monitoring.log_parser import smooth
            series = get_monitor().get_series()
            return loss_figure(
                series["steps"],
                series["loss"],
                smoothed=smooth(series["loss"]),
                title="Training Loss",
            )
        except Exception as exc:
            logger.warning("loss_chart_reflex: %s: %s", type(exc).__name__, exc)
            from distill.ui.components.loss_charts import loss_figure
            return loss_figure([], [], title="Training Loss — waiting...")

    def hardware_gauge_reflex(*_: Any, **__: Any) -> None:  # type: ignore[misc]
        return None

    def thermal_row_reflex() -> str:  # type: ignore[misc]
        """Return HTML gauges (Gradio mode)."""
        try:
            from distill.ui.components.hardware_gauges import build_gauges_html
            return build_gauges_html()
        except Exception as exc:
            logger.warning("thermal_row_reflex: %s: %s", type(exc).__name__, exc)
            return ""
