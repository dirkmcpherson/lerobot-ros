"""Reading a recording made by ``sysid.record``. Numpy only, so the training environment
(which has no lerobot) can read recordings too."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load(path: str | Path) -> dict:
    """The arrays of one recording, with ``meta`` parsed into a dict."""
    with np.load(path, allow_pickle=False) as f:
        rec = {k: f[k] for k in f.files}
    rec["meta"] = json.loads(str(rec["meta"]))
    return rec
