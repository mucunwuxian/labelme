"""The label colors are written out in labelme.app instead of being read from
matplotlib at startup. They must stay what matplotlib's tab20 gives."""

import subprocess
import sys

import numpy as np
import pytest


def test_label_colormap_matches_tab20():
    matplotlib = pytest.importorskip("matplotlib")
    from labelme.app import LABEL_COLORMAP

    # How the colormap used to be built when labelme.app was imported.
    cmap = matplotlib.colormaps["tab20"]
    keep_dark = [0, 2, 4, 6, 8, 10, 12, 16, 18]
    keep_light = [1, 3, 5, 7, 9, 11, 13, 17, 19]
    colors = [cmap(i / 20)[:3] for i in keep_dark + keep_light]
    expected = (np.array(colors, dtype=np.float32) * 255).astype(np.uint8)
    expected[3] = [183, 40, 46]
    expected[5] = [85, 107, 47]

    assert LABEL_COLORMAP.dtype == np.uint8
    assert LABEL_COLORMAP.tolist() == expected.tolist()


def test_starting_labelme_does_not_import_pyplot_or_osam():
    code = (
        "import sys, labelme.app, labelme.widgets, labelme._automation;"
        "print(sorted(m for m in ('matplotlib.pyplot', 'osam') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**__import__("os").environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert out.stdout.strip().splitlines()[-1] == "[]"
