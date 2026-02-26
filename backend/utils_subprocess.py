"""Subprocess runner – uses threads instead of asyncio subprocesses for Windows compatibility."""
from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def _run_sync(
    cmd: list[str],
    cwd: Optional[str],
    on_output: Optional[Callable[[str], None]],
    timeout: Optional[int],
) -> tuple[int, str]:
    """Synchronous subprocess runner (called inside a thread)."""
    try:
        process = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
        )
    except FileNotFoundError:
        msg = f"Command not found: {cmd[0]}"
        logger.error(msg)
        if on_output:
            on_output(f"ERROR: {msg}")
        return 127, msg

    lines: list[str] = []
    assert process.stdout is not None

    def _read():
        for raw_line in process.stdout:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            lines.append(line)
            if on_output:
                on_output(line)

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()

    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        msg = f"Command timed out after {timeout}s"
        lines.append(msg)
        if on_output:
            on_output(f"ERROR: {msg}")
        return -1, "\n".join(lines)

    reader.join(timeout=5)

    rc = process.returncode or 0
    output = "\n".join(lines)
    if rc != 0:
        logger.warning("Command exited with code %d: %s", rc, " ".join(str(c) for c in cmd))
    return rc, output


async def run_command(
    cmd: list[str],
    cwd: Optional[Path] = None,
    on_output: Optional[Callable[[str], None]] = None,
    timeout: Optional[int] = None,
) -> tuple[int, str]:
    """
    Run a command asynchronously via a thread pool, streaming output line-by-line.

    Uses subprocess.Popen in a thread instead of asyncio.create_subprocess_exec
    to avoid NotImplementedError on Windows event loops.

    Args:
        cmd: Command and arguments.
        cwd: Working directory.
        on_output: Callback for each output line (log streaming).
        timeout: Timeout in seconds (None = no timeout).

    Returns:
        (return_code, full_output_string)
    """
    cmd_str = " ".join(str(c) for c in cmd)
    logger.info("Running: %s", cmd_str)
    if on_output:
        on_output(f"$ {cmd_str}")

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        _run_sync,
        cmd,
        str(cwd) if cwd else None,
        on_output,
        timeout,
    )


def check_ffmpeg() -> bool:
    """Check if ffmpeg is available on PATH."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def check_demucs() -> bool:
    """Check if demucs is available."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "demucs", "--help"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
