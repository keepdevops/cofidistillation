"""Matplotlib helpers shared by the training and pipeline plots."""
from __future__ import annotations


def no_data_text(ax, label="No data yet"):
    ax.text(0.5, 0.5, label, ha="center", va="center",
            transform=ax.transAxes, color="gray", fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
