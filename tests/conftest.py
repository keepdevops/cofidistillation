"""Shared pytest setup: torch and mlx each bundle libomp, so allow both in one process."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
