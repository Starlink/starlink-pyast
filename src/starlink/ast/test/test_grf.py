"""Tests for the matplotlib implementation of the AST graphics interface."""

import unittest

import numpy.testing as npt
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import starlink.Grf as Grf  # noqa: E402

JUSTS = ["TL", "TC", "TR", "CL", "CC", "CR", "BL", "BC", "BR", "ML", "MC", "MR"]
UPS = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.6, 0.8), (-0.3, 0.95), (0.0, 0.0)]
STRINGS = ["12", "Galactic longitude", " 45 ", "a"]


def make_grf(xlim=(0.0, 300.0), ylim=(0.0, 200.0)):
    """A grf_matplotlib drawing into a drawn 8 by 6 inch Agg figure."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    fig.canvas.draw()
    return Grf.grf_matplotlib(ax), fig, ax


def reference_extent(grf, text, x, y, just, upx, upy):
    """The text box as TxExt computed it before the cache: draw a boxed Text
    artist, read the corners of its box, and remove the artist."""
    otext = grf.Text(text, x, y, just, upx, upy, boxprops={"boxstyle": "square,pad=0.0"})
    renderer = grf.find_renderer(grf.axes.get_figure())
    otext.draw(renderer)
    pix = otext.get_bbox_patch().get_verts()
    wcs = otext.get_transform().inverted().transform(pix)
    otext.remove()
    return tuple(float(wcs[i][0]) for i in range(4)) + tuple(float(wcs[i][1]) for i in range(4))


class TestGrfMatplotlib(unittest.TestCase):
    def setUp(self):
        self.grf, self.fig, self.ax = make_grf()
        self.addCleanup(plt.close, self.fig)

    def test_text_layout_matches_text_artist(self):
        for just in JUSTS:
            for upx, upy in UPS:
                x, y, va, ha, rot = self.grf._text_layout(150.0, 100.0, just, upx, upy)
                otext = self.grf.Text("12", 150.0, 100.0, just, upx, upy)
                self.assertEqual(otext.get_va(), va)
                self.assertEqual(otext.get_ha(), ha)
                self.assertAlmostEqual(otext.get_rotation(), rot % 360.0)
                npt.assert_allclose(otext.get_position(), (x, y))
                otext.remove()
