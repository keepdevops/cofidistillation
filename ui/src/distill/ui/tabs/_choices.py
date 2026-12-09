"""Teacher/student dropdown choices shared by the Configure and Full Auto tabs."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def teacher_choices() -> list[str]:
    try:
        from distill.config.presets import KNOWN_TEACHERS
        return KNOWN_TEACHERS
    except Exception:
        logger.exception("could not load KNOWN_TEACHERS")
        return []


def student_choices() -> list[str]:
    try:
        from distill.config.presets import KNOWN_STUDENTS
        return KNOWN_STUDENTS
    except Exception:
        logger.exception("could not load KNOWN_STUDENTS")
        return []
