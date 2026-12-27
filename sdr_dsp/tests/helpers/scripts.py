"""Load an example or tool script as a module, for tests that exercise it.

Examples and tools are scripts, not package modules, so a test imports them by
path. One loader here instead of a copy in every test file.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]       # the sdr_dsp/ directory


def load_script(relpath: str, name: str | None = None, *,
                dir_on_path: bool = False):
    """Execute PROJECT/relpath as a fresh module and return it.

    relpath:      e.g. "tools/preflight_collection.py".
    name:         module name; default "_" + the file's stem. The module is
                  registered in sys.modules under it (dataclasses need that).
    dir_on_path:  put the script's directory on sys.path first, for scripts
                  that import a sibling helper (e.g. examples/hackrf_capture.py).
    """
    path = PROJECT / relpath
    name = name or "_" + path.stem
    if dir_on_path and str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
