"""Run an exported script in a process of its own."""

from __future__ import annotations

import multiprocessing as mp
import os
import runpy
import time
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from pathlib import Path

_POLL_SECONDS = 0.05


class RenderError(RuntimeError):
    """The script did not draw its figure."""


def _draw(script: str, preview: str, config: str | None, status: Connection) -> None:
    """Run *script* in this process, save a PDF preview, and report a traceback or ``None``."""
    # PyInstaller's start-up hook gives each process an empty matplotlib folder, so the parent's
    # is restored before matplotlib is imported. Its font list then needs building only once.
    if config is not None:
        os.environ["MPLCONFIGDIR"] = config
    os.environ["MPLBACKEND"] = "agg"
    try:
        runpy.run_path(script, run_name="__main__")
        import matplotlib.pyplot as plt

        plt.savefig(preview, format="pdf")
    except Exception:
        status.send(traceback.format_exc())
    else:
        status.send(None)


def render(script: Path, preview: Path, *, poll: Callable[[], None], timeout: float = 120) -> None:
    """Run *script* to draw its figure, and save the same figure to *preview* as a PDF.

    ``poll`` is called while waiting and raises to cancel. However this returns or raises, the
    process has ended.
    """
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    arguments = (str(script), str(preview), os.environ.get("MPLCONFIGDIR"), sender)
    process = context.Process(target=_draw, args=arguments, daemon=True)
    deadline = time.monotonic() + timeout
    with receiver:
        process.start()
        sender.close()
        try:
            while not receiver.poll(_POLL_SECONDS):
                poll()
                if time.monotonic() > deadline:
                    raise RenderError(f"The figure was not drawn within {timeout:g} s.")
            failure = receiver.recv()
            process.join(_POLL_SECONDS * 20)
        except (EOFError, BrokenPipeError):  # Windows reports a closed pipe as broken
            process.join()
            raise RenderError(
                f"Drawing the figure stopped unexpectedly (exit code {process.exitcode})."
            ) from None
        finally:
            process.kill()
            process.join()
    if failure is not None:
        raise RenderError(f"The figure could not be drawn.\n\n{failure}")
