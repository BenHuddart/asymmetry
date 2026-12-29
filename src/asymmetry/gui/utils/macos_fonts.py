"""List installed macOS fonts through CoreText for Matplotlib's font cache."""

from __future__ import annotations

import ctypes
import os
import plistlib
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

_PATH_BYTES = 4096
_FONT_QUERY = ["system_profiler", "-xml", "SPFontsDataType"]


def available_font_files() -> list[str]:
    """Return the font files CoreText offers to applications."""
    frameworks = "/System/Library/Frameworks"
    foundation = ctypes.CDLL(f"{frameworks}/CoreFoundation.framework/CoreFoundation")
    core_text = ctypes.CDLL(f"{frameworks}/CoreText.framework/CoreText")
    pointer, index = ctypes.c_void_p, ctypes.c_long
    copy_urls = core_text.CTFontManagerCopyAvailableFontURLs
    copy_urls.argtypes, copy_urls.restype = [], pointer
    count = foundation.CFArrayGetCount
    count.argtypes, count.restype = [pointer], index
    item = foundation.CFArrayGetValueAtIndex
    item.argtypes, item.restype = [pointer, index], pointer
    write_path = foundation.CFURLGetFileSystemRepresentation
    write_path.argtypes = [pointer, ctypes.c_bool, ctypes.c_char_p, index]
    write_path.restype = ctypes.c_bool
    release = foundation.CFRelease
    release.argtypes, release.restype = [pointer], None

    urls = copy_urls()
    if not urls:
        raise OSError("CoreText returned no font list")
    buffer = ctypes.create_string_buffer(_PATH_BYTES)
    files = [
        os.fsdecode(buffer.value)
        for i in range(count(urls))
        if write_path(item(urls, i), True, buffer, _PATH_BYTES)
    ]
    release(urls)
    return files


@contextmanager
def core_text_font_report() -> Iterator[None]:
    """Answer Matplotlib's ``system_profiler`` font query from CoreText.

    Matplotlib runs that command when it first builds its font list, and it can
    take over ten seconds. Matplotlib also reads the standard font folders, so
    CoreText only has to supply fonts installed elsewhere. The font list stays
    complete for other programs that share Matplotlib's cache. Commands from
    other threads run as usual.
    """
    run = subprocess.check_output

    def answer(*args, **kwargs):
        if args != (_FONT_QUERY,):
            return run(*args, **kwargs)
        # A binary property list also holds file names that XML cannot.
        report = [{"_items": [{"path": path} for path in available_font_files()]}]
        return plistlib.dumps(report, fmt=plistlib.FMT_BINARY)

    subprocess.check_output = answer
    try:
        yield
    finally:
        subprocess.check_output = run
