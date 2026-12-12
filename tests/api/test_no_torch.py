"""Subprocess guard ensuring API and evaluation never import torch/timesfm/chronos (B4.6)."""

from __future__ import annotations

import subprocess
import sys


def test_subprocess_no_ml_imports() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import src.api.main; "
                "import src.evaluation.metrics; "
                "forbidden = {'torch', 'timesfm', 'chronos'}; "
                "found = forbidden & set(sys.modules); "
                "assert not found, f'Forbidden ML imports found: {found}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
