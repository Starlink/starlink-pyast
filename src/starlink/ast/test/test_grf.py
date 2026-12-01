"""Tests for the matplotlib implementation of the AST graphics interface."""

import unittest

import numpy
import numpy.testing as npt
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import starlink.Ast as Ast  # noqa: E402

import starlink.Grf as Grf  # noqa: E402

JUSTS = ["TL", "TC", "TR", "CL", "CC", "CR", "BL", "BC", "BR", "ML", "MC", "MR"]
UPS = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.6, 0.8), (-0.3, 0.95), (0.0, 0.0)]
STRINGS = ["12", "Galactic longitude", " 45 ", "a"]


def make_grf(xlim=(0.0, 300.0), ylim=(0.0, 200.0), xscale=None, nonpositive="clip"):
    """A grf_matplotlib drawing into a drawn 8 by 6 inch Agg figure."""
    fig, ax = plt.subplots(figsize=(8, 6), dpi=100)
    if xscale is not None:
        ax.set_xscale(xscale, nonpositive=nonpositive)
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

    def test_extent_matches_reference(self):
        configs = [
            {},
            {"ylim": (200.0, 0.0)},
            {"xlim": (0.0, 3000.0)},
            {"xlim": (1.0, 300.0), "xscale": "log", "nonpositive": "mask"},
        ]
        for config in configs:
            grf, fig, ax = make_grf(**config)
            self.addCleanup(plt.close, fig)
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            for fx, fy in ((0.5, 0.5), (0.1, 0.9)):
                x = xlim[0] + fx * (xlim[1] - xlim[0])
                y = ylim[0] + fy * (ylim[1] - ylim[0])
                for text in STRINGS:
                    for just in JUSTS:
                        for upx, upy in UPS:
                            with self.subTest(xlim=xlim, ylim=ylim, text=text, just=just, up=(upx, upy)):
                                got = grf.TxExt(text, x, y, just, upx, upy)
                                self.assertTrue(numpy.isfinite(got).all())
                                want = reference_extent(grf, text, x, y, just, upx, upy)
                                npt.assert_allclose(got, want, rtol=1e-6, atol=1e-6)

    def test_empty_text_gives_zero_box(self):
        self.assertEqual(self.grf.TxExt("", 150.0, 100.0, "CC", 0.0, 1.0), (0.0,) * 8)

    def test_corners_are_anticlockwise_from_bottom_left(self):
        box = self.grf.TxExt("Label", 150.0, 100.0, "BL", 0.0, 1.0)
        xb, yb = box[:4], box[4:]
        self.assertGreater(xb[1], xb[0])
        self.assertAlmostEqual(yb[1], yb[0])
        self.assertGreater(yb[2], yb[1])
        self.assertAlmostEqual(xb[2], xb[1])
        self.assertAlmostEqual(xb[3], xb[0])
        self.assertAlmostEqual(yb[3], yb[2])
        # Text reading downwards: the baseline runs down the page and
        # "up" points right.
        box = self.grf.TxExt("Label", 150.0, 100.0, "BL", 1.0, 0.0)
        xb, yb = box[:4], box[4:]
        self.assertLess(yb[1], yb[0])
        self.assertGreater(xb[2], xb[1])

    def test_rotated_box_is_tight(self):
        def sides(box):
            pts = self.ax.transData.transform(list(zip(box[:4], box[4:], strict=True)))
            return (((pts[1] - pts[0]) ** 2).sum() ** 0.5, ((pts[2] - pts[1]) ** 2).sum() ** 0.5)

        flat = sides(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.0, 1.0))
        tilted = sides(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.6, 0.8))
        npt.assert_allclose(tilted, flat, rtol=1e-6)

    def test_extent_is_measured_once_per_string(self):
        before = len(self.grf._extent_cache)
        self.grf.TxExt("270", 150.0, 100.0, "CC", 0.0, 1.0)
        self.grf.TxExt("270", 30.0, 180.0, "CC", 0.6, 0.8)
        self.assertEqual(len(self.grf._extent_cache), before + 1)

    def test_size_attribute_changes_box(self):
        def height(box):
            return max(box[4:]) - min(box[4:])

        small = height(self.grf.TxExt("Label", 150.0, 100.0, "CC", 0.0, 1.0))
        self.grf.Attr(Ast.grfSIZE, 2.0, Ast.grfTEXT)
        self.addCleanup(self.grf.Attr, Ast.grfSIZE, 1.0, Ast.grfTEXT)
        large = height(self.grf.TxExt("Label", 150.0, 100.0, "CC", 0.0, 1.0))
        self.assertGreater(large / small, 1.8)
        self.assertLess(large / small, 2.2)

    def test_font_attribute_changes_box(self):
        def width(box):
            return max(box[:4]) - min(box[:4])

        sans = width(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.0, 1.0))
        self.grf.Attr(Ast.grfFONT, 2, Ast.grfTEXT)
        self.addCleanup(self.grf.Attr, Ast.grfFONT, 1, Ast.grfTEXT)
        serif = width(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.0, 1.0))
        self.assertGreater(abs(serif - sans), 1e-3 * sans)

    def test_dpi_change_is_measured_afresh(self):
        def drawn_width(text):
            otext = self.grf.Text(text, 150.0, 100.0, "CC", 0.0, 1.0)
            self.fig.canvas.draw()
            box = otext.get_window_extent(self.fig.canvas.get_renderer())
            pts = self.ax.transData.inverted().transform([[box.x0, box.y0], [box.x1, box.y1]])
            otext.remove()
            return pts[1][0] - pts[0][0]

        def txext_width(text):
            box = self.grf.TxExt(text, 150.0, 100.0, "CC", 0.0, 1.0)
            return max(box[:4]) - min(box[:4])

        self.assertAlmostEqual(txext_width("Galactic"), drawn_width("Galactic"), places=6)
        self.fig.set_dpi(200)
        self.fig.canvas.draw()
        self.assertAlmostEqual(txext_width("Galactic"), drawn_width("Galactic"), places=6)
