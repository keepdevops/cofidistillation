"""Free a TCP port before the UI binds it, shared by both entry points."""
from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import time

logger = logging.getLogger(__name__)


def free_port(port: int) -> None:
    """SIGTERM any process listening on the given port, then wait a second."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return
    except OSError as exc:
        logger.warning("could not probe port %d: %s", port, exc)
        return
    result = subprocess.run(["lsof", "-ti", f":{port}"], capture_output=True, text=True)
    for pid_str in result.stdout.split():
        try:
            os.kill(int(pid_str), signal.SIGTERM)
            logger.info("sent SIGTERM to pid %s holding port %d", pid_str, port)
        except (ProcessLookupError, ValueError) as exc:
            logger.warning("could not signal %r on port %d: %s", pid_str, port, exc)
    time.sleep(1)
