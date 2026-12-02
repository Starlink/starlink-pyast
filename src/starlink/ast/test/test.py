import copy
import filecmp
import gc
import math
import os
import os.path
import subprocess
import sys
import unittest

import numpy as np
import numpy.testing as npt

import starlink.Ast

#  A class that defines Channel source and sink functions that store text
#  in an internal list.


class TextStream:
    def __init__(self):
        self.reset()

    def reset(self):
        self.reset_sink()
        self.reset_source()

    def reset_sink(self):
        self.text = []

    def reset_source(self):
        self.index = 0

    def astsink(self, text):
        self.text.append(text)

    def astsource(self):
        if self.index < len(self.text):
            result = self.text[self.index]
            self.index += 1
        else:
            result = None
        return result

    def get(self):
        return copy.deepcopy(self.text)


#  A dummy object used to test channel error reporting.
class DummyStream:
    pass


#  A class that provides primitive graphics operatons for a Plot. All it
#  does is record the values supplied to it by the Plot class.


class DummyGrf:
    def __init__(self):
        self.Reset()

    def Reset(self):
        self.linex = []
        self.liney = []
        self.nline = 0
        self.markx = []
        self.marky = []
        self.markt = []
        self.nmark = 0
        self.attr = []
        self.value = []
        self.prim = []
        self.textt = []
        self.textx = []
        self.texty = []
        self.textj = []
        self.ntext = 0

    def Attr(self, attr, value, prim):
        self.attr += [attr]
        self.value += [value]
        self.prim += [prim]
        return 1

    def BBuf(self):
        return 0

    def Cap(self, cap, value):
        if cap == starlink.Ast.grfSCALES:
            return 1
        if cap == starlink.Ast.grfMJUST or cap == starlink.Ast.grfESC:
            return 0
        return 0

    def EBuf(self):
        return 0

    def Flush(self):
        return 0

    def Line(self, n, x, y):
        self.linex.extend(x)
        self.liney.extend(y)
        self.nline += n

    def Mark(self, n, x, y, type):
        self.markx.extend(x)
        self.marky.extend(y)
        self.markt += (type,)
        self.nmark += n

    def Qch(self):
        return (1.0, 1.0)

    def Scales(self):
        return (1.0, 1.0)

    def Text(self, text, x, y, just, upx, upy):
        self.textt += [text]
        self.textx += [x]
        self.texty += [y]
        self.textj += [just]
        self.ntext += 1

    def TxExt(self, text, x, y, just, upx, upy):
        return (x - 0.1, x + 0.1, x + 0.1, x - 0.1, y - 0.1, y - 0.1, y + 0.1, y + 0.1)

    def IntToCol(self, col):
        if col == 0:
            return "red"
        if col == 1:
            return "blue"
        if col == 2:
            return "green"
        return None

    def ColToInt(self, col):
        if col == "red":
            return 0
        if col == "blue":
            return 1
        if col == "green":
            return 2
        try:
            return int(col)
        except ValueError:
            return None


#  Tester


def outcome(func):
    """Call a function and report how it failed.

    Returns the exception raised by the call and any exception that the
    call left pending for later code to trip over.
    """
    raised = None
    try:
        func()
    except Exception as e:
        raised = e
    pending = None
    try:
        format(1, "d")
        sorted([2, 1])
    except Exception as e:
        pending = e
    return raised, pending


class TestAst(unittest.TestCase):
    def test_Static(self):
        self.assertEqual(starlink.Ast.tunec("HRDel"), "%-%^50+%s70+h%+")
        starlink.Ast.tunec("HRDel", "fred")
        self.assertEqual(starlink.Ast.tunec("HRDel"), "fred")
        self.assertEqual(starlink.Ast.escapes(1), 0)
        self.assertEqual(starlink.Ast.escapes(0), 1)
        self.assertEqual(starlink.Ast.escapes(-1), 0)
        self.assertEqual(starlink.Ast.tune("ObjectCaching", 1), 0)
        self.assertEqual(starlink.Ast.tune("ObjectCaching", starlink.Ast.TUNULL), 1)
        self.assertEqual(starlink.Ast.tune("ObjectCaching", 0), 1)
        self.assertGreaterEqual(starlink.Ast.version(), 5007002)
        self.assertTrue(os.path.isfile(os.path.join(starlink.Ast.get_include(), "star", "pyast.h")))

    def test_Object(self):
        with self.assertRaises(TypeError):
            starlink.Ast.Object()

    def test_ZoomMap(self):
        # Since other tests can run before this tests run and may not have
        # triggered garbage collection, it is possible for the reference
        # count for ZoomMap to be greater than 0. Force the garbage collector
        # to run to ensure that the test starts with a known state.
        gc.collect()
        zoommap = starlink.Ast.ZoomMap(1, 1.2)
        self.assertEqual(zoommap.Class, "ZoomMap")
        self.assertIsInstance(zoommap, starlink.Ast.ZoomMap)
        start_n = 0
        self.assertEqual(zoommap.Nobject, start_n + 1)
        with self.assertRaises(AttributeError):
            zoommap.fred = 1.0
        with self.assertRaises(TypeError):
            zoommap.ID = 1.0
        zoommap.ID = "Hello there"
        self.assertEqual(zoommap.ID, "Hello there")
        self.assertEqual(zoommap.get("ID"), "Hello there")
        self.assertTrue(zoommap.test("ID"))
        zoommap.clear("ID")
        self.assertFalse(zoommap.test("ID"))
        self.assertEqual(zoommap.ID, "")
        zoommap.set("ID=fred")
        self.assertEqual(zoommap.ID, "fred")
        self.assertTrue(zoommap.UseDefs)
        self.assertEqual(zoommap.Nin, 1)
        self.assertEqual(zoommap.Nout, 1)
        self.assertAlmostEqual(zoommap.Zoom, 1.2)
        zoommap.Zoom = -1.3
        self.assertAlmostEqual(zoommap.Zoom, -1.3)
        self.assertAlmostEqual(float(zoommap.get("Zoom")), -1.3)
        zm = copy.deepcopy(zoommap)
        self.assertEqual(zoommap.Nobject, start_n + 2)
        self.assertIsInstance(zm, starlink.Ast.ZoomMap)
        self.assertAlmostEqual(zm.Zoom, -1.3)
        self.assertAlmostEqual(zoommap.Zoom, -1.3)
        zm.Zoom = 3.0
        self.assertAlmostEqual(zm.Zoom, 3.0)
        self.assertAlmostEqual(zoommap.Zoom, -1.3)
        zm2 = zoommap.copy()
        self.assertEqual(zoommap.Nobject, start_n + 3)
        self.assertIsInstance(zm2, starlink.Ast.ZoomMap)
        self.assertAlmostEqual(zm2.Zoom, -1.3)
        self.assertAlmostEqual(zoommap.Zoom, -1.3)
        zm2.Zoom = 3.0
        self.assertAlmostEqual(zm2.Zoom, 3.0)
        self.assertAlmostEqual(zoommap.Zoom, -1.3)
        zm2 = None
        self.assertEqual(zoommap.Nobject, start_n + 2)
        self.assertTrue(zoommap.same(zoommap))
        self.assertFalse(zoommap.same(zm))
        del zm
        self.assertEqual(zoommap.Nobject, start_n + 1)
        self.assertTrue(zoommap.hasattribute("ID"))
        self.assertFalse(zoommap.hasattribute("FID"))
        self.assertTrue(zoommap.isaobject())
        self.assertTrue(zoommap.isamapping())
        self.assertTrue(zoommap.isazoommap())

        self.assertEqual(zoommap.RefCount, 1)
        with self.assertRaises(AttributeError):
            zoommap.Nin = 3
        with self.assertRaises(starlink.Ast.AstError):
            zoommap = starlink.Ast.ZoomMap(1, 0)
        with self.assertRaises(starlink.Ast.ZOOMI):
            zoommap = starlink.Ast.ZoomMap(1, 0)
        zoommap = starlink.Ast.ZoomMap(1, 12.25, "Zoom=2.1")
        self.assertAlmostEqual(zoommap.Zoom, 2.1)
        with self.assertRaises(starlink.Ast.NOWRT):
            zoommap = starlink.Ast.ZoomMap(1, 12.25, "Nin=3")

        self.assertTrue(starlink.Ast.ZoomMap(1, 1.0).simplify().isaunitmap())

        zoommap.lock(1)
        zoommap.unlock(1)

        # Test options handling
        zoommap = starlink.Ast.ZoomMap(1, 1.0)
        self.assertEqual(zoommap.Zoom, 1.0)

        zoommap = starlink.Ast.ZoomMap(1, 1.0, options=" ")
        self.assertEqual(zoommap.Zoom, 1.0)

        zoommap = starlink.Ast.ZoomMap(1, 1.0, options="Zoom=2.5")
        self.assertEqual(zoommap.Zoom, 2.5)

        zoommap = starlink.Ast.ZoomMap(1, 1.0, options=None)
        self.assertEqual(zoommap.Zoom, 1.0)

        with self.assertRaises(starlink.Ast.BADAT):
            zoommap = starlink.Ast.ZoomMap(1, 1.0, options="Unrecognized=2.5")

        with self.assertRaises(TypeError):
            starlink.Ast.ZoomMap(1, 1.0, options=2.5)

        with self.assertRaises(TypeError):
            starlink.Ast.ZoomMap(1, 1.0, options="Zoom=δεν")

    def test_FrameSimple(self):
        frame = starlink.Ast.Frame(2, "label(1)=a b,label(2)=c d")
        self.assertIsInstance(frame, starlink.Ast.Frame)
        self.assertEqual(frame.Nin, 2)
        self.assertEqual(frame.Nout, 2)
        testtitle = "Test Frame"
        frame.Title = testtitle
        self.assertEqual(frame.Title, testtitle)
        self.assertEqual(frame.get("Title"), testtitle)
        self.assertEqual(frame.Label_1, "a b")
        self.assertEqual(frame.Label_2, "c d")
        frame.Label_2 = "A new label"
        self.assertEqual(frame.Label_2, "A new label")
        frame.Label_2 = None
        self.assertEqual(frame.Label_2, "Axis 2")

        # Some methods

    def test_FrameAngle(self):
        frame = starlink.Ast.Frame(2)
        angle = frame.angle([4, 3], [0, 0], [4, 0])
        self.assertEqual(angle, math.atan2(3, 4))

    def test_FrameAxis(self):
        frame = starlink.Ast.Frame(2)
        angle = frame.axangle([0, 0], [4, 3], 1)
        self.assertEqual(angle, -math.atan2(3, 4))
        distance = frame.axdistance(1, 0, 4)
        self.assertEqual(distance, 4)
        axoffset = frame.axoffset(1, 1, 4)
        self.assertEqual(axoffset, 5)

    def test_FrameDistance(self):
        frame = starlink.Ast.Frame(2)
        distance = frame.distance([0, 0], [4, 3])
        self.assertEqual(distance, 5)

    def test_FrameFormat(self):
        frame = starlink.Ast.Frame(2)
        format = frame.format(1, 55.270)
        self.assertEqual(format, "55.27")

    def test_FrameIntersect(self):
        frame = starlink.Ast.Frame(2)
        cross = frame.intersect([-1, 1], [1, 1], [0, 0], [2, 2])
        self.assertEqual(cross[0], 1.0)
        self.assertEqual(cross[1], 1.0)

    def test_FrameMatchAxes(self):
        frame = starlink.Ast.Frame(2)
        frame2 = starlink.Ast.Frame(3)
        axes = frame.matchaxes(frame2)
        self.assertEqual(axes[0], 1)
        self.assertEqual(axes[1], 2)
        self.assertEqual(axes[2], 0)

    def test_FrameNorm(self):
        frame = starlink.Ast.Frame(2)

        coords = [3, 2]
        ncoords = frame.norm(coords)
        self.assertEqual(len(ncoords), 2)
        self.assertEqual(ncoords[0], coords[0])

        coords = [[3, -3, 0], [2, -2, 0]]
        ncoords = frame.norm(coords)
        self.assertEqual(len(ncoords), 2)
        self.assertEqual(len(ncoords[0]), 3)
        self.assertEqual(ncoords[0][0], coords[0][0])
        self.assertEqual(ncoords[1][2], coords[1][2])
        self.assertEqual(ncoords[0][2], coords[0][2])
        self.assertEqual(ncoords[1][0], coords[1][0])

    def test_FrameNormPoints(self):
        sky = starlink.Ast.SkyFrame()
        sky.permaxes([2, 1])

        pin = np.array([[6.1, 6.1, 0.04, 0.04], [0.2, -0.2, -0.2, 0.2]])
        pout = sky.normpoints(pin)

        self.assertAlmostEqual(pout[0][0], pin[0][0] - 2 * math.pi)
        self.assertAlmostEqual(pout[0][1], pin[0][1] - 2 * math.pi)
        self.assertAlmostEqual(pout[0][2], pin[0][2])
        self.assertAlmostEqual(pout[0][3], pin[0][3])

        self.assertAlmostEqual(pout[1][0], pin[1][0])
        self.assertAlmostEqual(pout[1][1], pin[1][1])
        self.assertAlmostEqual(pout[1][2], pin[1][2])
        self.assertAlmostEqual(pout[1][3], pin[1][3])

    def test_FrameOffset(self):
        frame = starlink.Ast.Frame(2)
        point = frame.offset([0, 0], [4, 3], 10)
        self.assertEqual(point[0], 8)
        self.assertEqual(point[1], 6)
        direction, point = frame.offset2([0, 0], math.atan2(4, 3), 10)
        self.assertAlmostEqual(point[0], 8)
        self.assertAlmostEqual(point[1], 6)

    def test_FramePerm(self):
        frame = starlink.Ast.Frame(2)
        frame.permaxes([2, 1])
        nframe, mapping = frame.pickaxes([2])
        self.assertEqual(nframe.Nin, 1)
        self.assertIsInstance(frame, starlink.Ast.Frame)
        self.assertIsInstance(mapping, starlink.Ast.PermMap)
        self.assertEqual(mapping.Nin, 2)
        self.assertEqual(mapping.Nout, 1)

    def test_FrameConvert(self):
        frame = starlink.Ast.Frame(2)
        nframe = starlink.Ast.Frame(2)
        fset = frame.convert(nframe)
        self.assertIsInstance(fset, starlink.Ast.FrameSet)
        self.assertEqual(fset.Nframe, 2)
        fset2 = fset.findframe(nframe)
        self.assertIsInstance(fset2, starlink.Ast.FrameSet)

    def test_FrameResolve(self):
        frame = starlink.Ast.Frame(2)
        point4, d1, d2 = frame.resolve([0, 0], [3, 3], [0, 4])
        self.assertAlmostEqual(d1, 2 * math.sqrt(2))
        self.assertAlmostEqual(d2, 2 * math.sqrt(2))

    def test_FrameUnformat(self):
        frame = starlink.Ast.Frame(2)
        nchars, value = frame.unformat(1, "56.4 #")
        self.assertEqual(nchars, 5)
        self.assertAlmostEqual(value, 56.4)

    def test_FrameActiveUnit(self):
        frame = starlink.Ast.Frame(2)
        self.assertFalse(frame.ActiveUnit)
        frame.ActiveUnit = True
        self.assertTrue(frame.ActiveUnit)

    def test_FrameSet(self):
        frame = starlink.Ast.Frame(2)
        frameset = starlink.Ast.FrameSet(frame)
        self.assertIsInstance(frameset, starlink.Ast.FrameSet)
        self.assertEqual(frameset.Nframe, 1)
        frame2a = starlink.Ast.Frame(2, "Domain=FRED")
        map2a = starlink.Ast.UnitMap(2)
        frameset.addframe(1, map2a, frame2a)
        self.assertEqual(frameset.Nframe, 2)
        frame2 = frameset.getframe(1)
        self.assertTrue(frame2.same(frame))
        mapping = frameset.getmapping(1, 2)
        self.assertIsInstance(mapping, starlink.Ast.UnitMap)
        ok, nnode, iframen, mapn, parent = frameset.getnode(1)
        framen = frameset.getframe(iframen)
        self.assertTrue(ok)
        self.assertEqual(nnode, 2)
        self.assertEqual(str(framen), str(frame2a))
        self.assertEqual(str(mapn), str(map2a))
        self.assertEqual(parent, 0)
        frameset.remapframe(1, starlink.Ast.UnitMap(2))
        frameset.removeframe(1)
        self.assertEqual(frameset.Nframe, 1)

    def test_Mapping(self):
        with self.assertRaises(TypeError):
            starlink.Ast.Mapping()
        zoommap = starlink.Ast.ZoomMap(1, 1.2)
        map1, map2, series, invert1, invert2 = zoommap.decompose()
        self.assertIsInstance(map1, starlink.Ast.ZoomMap)
        self.assertAlmostEqual(map1.Zoom, 1.2)
        self.assertIsNone(map2)
        self.assertFalse(invert1)
        self.assertFalse(invert2)
        self.assertTrue(series)
        self.assertFalse(zoommap.Invert)
        zoommap.Invert = True
        self.assertTrue(zoommap.Invert)
        zoommap.invert()
        self.assertFalse(zoommap.Invert)
        self.assertTrue(zoommap.IsLinear)
        self.assertFalse(zoommap.IsSimple)
        self.assertFalse(zoommap.Report)
        self.assertTrue(zoommap.TranForward)
        self.assertTrue(zoommap.TranInverse)

        xin = np.linspace(-1, 1, 10)
        xout = zoommap.tran(xin)
        d = (1.2 * xin - xout) ** 2
        self.assertEqual(d.sum(), 0.0)

        xa = [0.0, 1.0, 2.0, -1.0, -2.0, -3.0, 1.0, 2.0, 4.0, 5.0]
        zoommap.tran(xa, True, xout)
        d = (1.2 * np.array(xa) - xout) ** 2
        self.assertEqual(d.sum(), 0.0)

        zoommap = starlink.Ast.ZoomMap(3, 2.0)
        pin = np.array([[1.0, 2.0, 3], [0.0, 1.0, 2], [2.0, 3.0, 4]])
        pout = zoommap.tran(pin, False)
        d = (0.5 * pin - pout) ** 2
        self.assertEqual(d.sum(), 0.0)

        zoommap = starlink.Ast.ZoomMap(2, 2.0)
        pout = zoommap.trangrid([1, 0], [3, 2], 0.001, 100, True)
        answer = np.array(
            [[2.0, 4.0, 6.0, 2.0, 4.0, 6.0, 2.0, 4.0, 6.0], [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 4.0, 4.0, 4.0]],
        )
        d = (answer - pout) ** 2
        self.assertEqual(d.sum(), 0.0)

        islin, fit = zoommap.linearapprox([1, 0], [3, 2], 0.001)
        answer = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 2.0])
        d = (answer - fit) ** 2
        self.assertEqual(d.sum(), 0.0)
        self.assertTrue(islin)

        lb, ub, xl, xu = zoommap.mapbox([1, 0], [3, 2], 2)
        self.assertEqual(lb, 0)
        self.assertEqual(ub, 4)
        self.assertEqual(xl[1], 0)
        self.assertEqual(xu[1], 2)

        isquad, fit, rms = zoommap.quadapprox([1, 0], [3, 2], 3, 3)

        self.assertTrue(isquad)
        self.assertEqual(rms, 0.0)
        answer = np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0])
        d = (answer - fit) ** 2
        self.assertEqual(d.sum(), 0.0)

        self.assertEqual(zoommap.rate([1, 1], 2, 2), 2.0)
        self.assertEqual(zoommap.rate([1, 1], 1, 2), 0.0)

        data_in = np.array(
            [
                [
                    1.0,
                    2.0,
                    3.0,
                ],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ],
        )
        zoommap = starlink.Ast.ZoomMap(2, 1.0)
        out, outv = zoommap.rebin(
            0.5,
            [1, 0],
            [3, 2],
            data_in,
            None,
            starlink.Ast.NEAREST,
            None,
            starlink.Ast.USEBAD,
            0.0,
            100,
            starlink.Ast.BAD,
            [2, 0],
            [5, 2],
            [1, 0],
            [3, 2],
        )

        answer = np.array(
            [
                [2.0, 3.0, starlink.Ast.BAD, starlink.Ast.BAD],
                [5.0, 6.0, starlink.Ast.BAD, starlink.Ast.BAD],
                [8.0, 9.0, starlink.Ast.BAD, starlink.Ast.BAD],
            ],
        )
        d = (answer - out) ** 2
        self.assertEqual(d.sum(), 0.0)
        self.assertIsNone(outv)

        data_in = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.intc)
        data_out = np.empty((3, 2), dtype=np.intc)  # 3 rows 2 cols
        weights = np.zeros((3, 2), dtype=np.double)  # 3 rows 2 cols

        #  The bounds supplied to AST here are in the form [col num, row num]
        flags = starlink.Ast.USEBAD | starlink.Ast.REBININIT
        nused = 0
        nused = zoommap.rebinseq(
            0.5,
            [1, 0],
            [3, 2],
            data_in,
            None,
            starlink.Ast.LINEAR,
            None,
            flags,
            0.0,
            100,
            -999,
            [3, 0],
            [4, 2],
            [1, 1],
            [3, 2],
            data_out,
            None,
            weights,
            nused,
        )
        flags = starlink.Ast.USEBAD | starlink.Ast.REBINEND
        nused = zoommap.rebinseq(
            0.5,
            [1, 0],
            [3, 2],
            data_in,
            None,
            starlink.Ast.LINEAR,
            None,
            flags,
            0.0,
            100,
            -999,
            [3, 0],
            [4, 2],
            [1, 1],
            [3, 2],
            data_out,
            None,
            weights,
            nused,
        )

        answer = np.array([[-999, -999], [6.0, -999], [9.0, -999]])
        d = (answer - data_out) ** 2
        self.assertEqual(d.sum(), 0.0)
        self.assertEqual(nused, 4)

        data_in = np.array(
            [
                [
                    1.0,
                    2.0,
                    3.0,
                ],
                [4.0, 5.0, 6.0],
                [7.0, 8.0, 9.0],
            ],
        )

        zoommap = starlink.Ast.ZoomMap(2, 1.0)
        npix, out, outv = zoommap.resample(
            [1, 0],
            [3, 2],
            data_in,
            None,
            starlink.Ast.NEAREST,
            None,
            starlink.Ast.USEBAD,
            0.0,
            100,
            starlink.Ast.BAD,
            [2, 0],
            [4, 2],
            [2, 0],
            [4, 2],
        )

        answer = np.array(
            [[2.0, 3.0, starlink.Ast.BAD], [5.0, 6.0, starlink.Ast.BAD], [8.0, 9.0, starlink.Ast.BAD]],
        )
        d = (answer - out) ** 2
        self.assertEqual(d.sum(), 0.0)
        self.assertIsNone(outv)
        self.assertEqual(npix, 3)

    def test_PermMap(self):
        permmap = starlink.Ast.PermMap([2, 1, 3], [1, 2])
        self.assertIsInstance(permmap, starlink.Ast.PermMap)
        self.assertEqual(permmap.Nin, 3)
        self.assertEqual(permmap.Nout, 2)

    def test_ShiftMap(self):
        shiftmap = starlink.Ast.ShiftMap([1, 2])
        self.assertIsInstance(shiftmap, starlink.Ast.ShiftMap)
        self.assertIsInstance(shiftmap, starlink.Ast.Mapping)
        self.assertEqual(shiftmap.Nout, 2)

    def test_UnitNormMap(self):
        unitnormmap = starlink.Ast.UnitNormMap([1, 2])
        self.assertIsInstance(unitnormmap, starlink.Ast.UnitNormMap)
        self.assertIsInstance(unitnormmap, starlink.Ast.Mapping)
        self.assertEqual(unitnormmap.Nin, 2)
        self.assertEqual(unitnormmap.Nout, 3)

    def test_SphMap(self):
        sphmap = starlink.Ast.SphMap("UnitRadius=1")
        self.assertIsInstance(sphmap, starlink.Ast.SphMap)
        self.assertIsInstance(sphmap, starlink.Ast.Mapping)
        self.assertEqual(sphmap.Nout, 2)
        self.assertTrue(sphmap.UnitRadius)

    def test_RateMap(self):
        ratemap = starlink.Ast.RateMap(starlink.Ast.UnitMap(2))
        self.assertIsInstance(ratemap, starlink.Ast.RateMap)
        self.assertIsInstance(ratemap, starlink.Ast.Mapping)
        self.assertEqual(ratemap.Nout, 1)

    def test_WcsMap(self):
        wcsmap = starlink.Ast.WcsMap()
        self.assertIsInstance(wcsmap, starlink.Ast.WcsMap)
        self.assertIsInstance(wcsmap, starlink.Ast.Mapping)
        self.assertEqual(wcsmap.Nout, 2)
        with self.assertRaises(starlink.Ast.WCSTY):
            wcsmap = starlink.Ast.WcsMap(2, 4000, 1, 2)
        wcsmap.set("PV2_0=1.2")
        self.assertAlmostEqual(wcsmap.ProjP_0, 1.2)
        self.assertEqual(wcsmap.WcsType, starlink.Ast.TAN)

    def test_PcdMap(self):
        pcdmap = starlink.Ast.PcdMap(0.2, [1, 2])
        self.assertIsInstance(pcdmap, starlink.Ast.PcdMap)
        self.assertIsInstance(pcdmap, starlink.Ast.Mapping)
        self.assertEqual(pcdmap.Nout, 2)
        self.assertEqual(pcdmap.Disco, 0.2)
        with self.assertRaises(ValueError):
            pcdmap = starlink.Ast.PcdMap(0.5, [1, 2, 3])

    def test_LutMap(self):
        lutmap = starlink.Ast.LutMap([1, 2, 3, 4, 5], 1, 0.5)
        self.assertIsInstance(lutmap, starlink.Ast.LutMap)
        self.assertIsInstance(lutmap, starlink.Ast.Mapping)
        self.assertEqual(lutmap.Nout, 1)

    def test_UnitMap(self):
        unitmap = starlink.Ast.UnitMap(3)
        self.assertIsInstance(unitmap, starlink.Ast.UnitMap)
        self.assertEqual(unitmap.Nin, 3)

    def test_SlaMap(self):
        slamap = starlink.Ast.SlaMap()
        self.assertIsInstance(slamap, starlink.Ast.SlaMap)
        self.assertEqual(slamap.Nin, 2)

    def test_SpecMap(self):
        specmap = starlink.Ast.SpecMap(3)
        self.assertIsInstance(specmap, starlink.Ast.SpecMap)
        self.assertEqual(specmap.Nin, 3)

    def test_GrismMap(self):
        grismmap = starlink.Ast.GrismMap("GrismM=1")
        self.assertIsInstance(grismmap, starlink.Ast.GrismMap)
        self.assertIsInstance(grismmap, starlink.Ast.Mapping)
        self.assertEqual(grismmap.GrismM, 1)

    def test_WinMap(self):
        with self.assertRaises(ValueError):
            winmap = starlink.Ast.WinMap([1], [1, 2], [3, 4], [5, 6])
        winmap = starlink.Ast.WinMap([1, 1], [2, 2], [1, 1], [3, 3])
        self.assertIsInstance(winmap, starlink.Ast.WinMap)
        self.assertEqual(winmap.Nin, 2)

    def test_NormMap(self):
        with self.assertRaises(TypeError):
            normmap = starlink.Ast.NormMap(starlink.Ast.UnitMap(1))
        normmap = starlink.Ast.NormMap(starlink.Ast.Frame(2))
        self.assertIsInstance(normmap, starlink.Ast.NormMap)
        self.assertEqual(normmap.Nin, 2)

    def test_TimeMap(self):
        with self.assertRaises(ValueError):
            timemap = starlink.Ast.TimeMap(1)
        timemap = starlink.Ast.TimeMap()
        self.assertIsInstance(timemap, starlink.Ast.TimeMap)
        self.assertIsInstance(timemap, starlink.Ast.Mapping)
        self.assertEqual(timemap.Nin, 1)
        timemap.timeadd("BEPTOMJD", [560, 720])
        with self.assertRaises(starlink.Ast.TIMIN):
            timemap.timeadd("UNRECOGNIZED", [1])

    def test_CmpFrame(self):
        cmpframe = starlink.Ast.CmpFrame(starlink.Ast.Frame(2), starlink.Ast.Frame(2))
        self.assertIsInstance(cmpframe, starlink.Ast.CmpFrame)
        self.assertIsInstance(cmpframe, starlink.Ast.Frame)

    def test_CmpMap(self):
        cmpmap = starlink.Ast.CmpMap(starlink.Ast.UnitMap(2), starlink.Ast.UnitMap(2), True)
        self.assertIsInstance(cmpmap, starlink.Ast.CmpMap)
        self.assertIsInstance(cmpmap, starlink.Ast.Mapping)

        unitmap1 = starlink.Ast.UnitMap(2)
        unitmap2 = starlink.Ast.UnitMap(2)
        zoommap1 = starlink.Ast.ZoomMap(2, 1.5)
        zoommap2 = starlink.Ast.ZoomMap(2, 2.0)
        shiftmap = starlink.Ast.ShiftMap([-1.0, -1.0])
        maplist = [unitmap1, zoommap1, shiftmap, unitmap2, zoommap2]
        invlist = [0, 0, 0, 0, 1]
        (result, newmaplist, newinvlist) = shiftmap.mapmerge(2, True, maplist, invlist)
        self.assertEqual(result, 1)
        self.assertEqual(len(newmaplist), 4)
        self.assertEqual(len(newinvlist), 4)
        self.assertIsInstance(newmaplist[0], starlink.Ast.UnitMap)
        self.assertIsInstance(newmaplist[1], starlink.Ast.WinMap)
        self.assertIsInstance(newmaplist[2], starlink.Ast.UnitMap)
        self.assertIsInstance(newmaplist[3], starlink.Ast.ZoomMap)

        del newmaplist
        del maplist
        del unitmap1, zoommap1, shiftmap, unitmap2, zoommap2

        zoommap = starlink.Ast.ZoomMap(2, 2.0)
        unitmap = starlink.Ast.UnitMap(1)
        cmpmap = starlink.Ast.CmpMap(zoommap, unitmap, False)
        out, map = cmpmap.mapsplit(3)

        self.assertIsInstance(map, starlink.Ast.UnitMap)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], 3)
        self.assertEqual(out[1], 0)
        self.assertEqual(out[2], 0)

    def test_TranMap(self):
        tranmap = starlink.Ast.TranMap(starlink.Ast.UnitMap(2), starlink.Ast.UnitMap(2))
        self.assertIsInstance(tranmap, starlink.Ast.TranMap)
        self.assertIsInstance(tranmap, starlink.Ast.Mapping)
        with self.assertRaises(TypeError):
            tranmap = starlink.Ast.TranMap(starlink.Ast.UnitMap(1), [1])

    def test_SpecFrame(self):
        specframe = starlink.Ast.SpecFrame()
        self.assertIsInstance(specframe, starlink.Ast.Frame)
        self.assertIsInstance(specframe, starlink.Ast.SpecFrame)
        sky = starlink.Ast.SkyFrame()
        specframe.setrefpos(sky, 0, 1)
        refpos = specframe.getrefpos(sky)
        self.assertAlmostEqual(refpos[0], 0, 5)
        self.assertAlmostEqual(refpos[1], 1)
        self.assertEqual(
            specframe.InternalUnit_1,
            specframe.Unit_1,
        )

    def test_DSBSpecFrame(self):
        dsbspecframe = starlink.Ast.DSBSpecFrame("IF=4.0,AlignSideBand=1")
        self.assertIsInstance(dsbspecframe, starlink.Ast.Frame)
        self.assertIsInstance(dsbspecframe, starlink.Ast.SpecFrame)
        self.assertIsInstance(dsbspecframe, starlink.Ast.DSBSpecFrame)
        self.assertTrue(dsbspecframe.AlignSideBand)
        self.assertEqual(dsbspecframe.IF, 4.0)

    def test_SkyFrame(self):
        skyframe = starlink.Ast.SkyFrame()
        self.assertIsInstance(skyframe, starlink.Ast.Frame)
        self.assertIsInstance(skyframe, starlink.Ast.SkyFrame)
        mapping = skyframe.skyoffsetmap()
        self.assertIsInstance(mapping, starlink.Ast.Mapping)
        self.assertEqual(skyframe.InternalUnit_1, "rad")
        self.assertEqual(skyframe.InternalUnit_2, "rad")

    def test_TimeFrame(self):
        tframe = starlink.Ast.TimeFrame("TimeScale=TAI")
        self.assertIsInstance(tframe, starlink.Ast.Frame)
        self.assertEqual(tframe.TimeScale, "TAI")
        self.assertGreater(tframe.currenttime(), 55700.0)

    def test_FluxFrame(self):
        fframe = starlink.Ast.FluxFrame()
        self.assertIsInstance(fframe, starlink.Ast.Frame)
        self.assertIsInstance(fframe, starlink.Ast.FluxFrame)

    def test_SpecFluxFrame(self):
        sfframe = starlink.Ast.SpecFluxFrame(
            starlink.Ast.SpecFrame(),
            starlink.Ast.FluxFrame(57, starlink.Ast.SpecFrame()),
        )
        self.assertIsInstance(sfframe, starlink.Ast.Frame)
        self.assertIsInstance(sfframe, starlink.Ast.CmpFrame)
        self.assertIsInstance(sfframe, starlink.Ast.SpecFluxFrame)

    def test_Box(self):
        box = starlink.Ast.Box(starlink.Ast.Frame(2), 1, [0, 0], [3, 4])
        self.assertIsInstance(box, starlink.Ast.Box)
        self.assertIsInstance(box, starlink.Ast.Region)
        self.assertIsInstance(box, starlink.Ast.Frame)
        self.assertIsInstance(box.getregionframe(), starlink.Ast.Frame)
        lbnd, ubnd = box.getregionbounds()
        self.assertEqual(lbnd[0], 0)
        self.assertEqual(ubnd[0], 3)
        testbox = starlink.Ast.Box(starlink.Ast.Frame(2), 1, [1, 1], [4, 5])
        overlap = box.overlap(testbox)
        self.assertEqual(overlap, 4)
        self.assertTrue(box.removeregions().isaframe())

        centre, radius = box.getregiondisc()
        self.assertAlmostEqual(centre[0], 1.5)
        self.assertAlmostEqual(centre[1], 2.0)
        self.assertAlmostEqual(radius, 2.5000025)

    def test_MapRegion(self):
        box = starlink.Ast.Box(starlink.Ast.Frame(2), 1, [0, 0], [3, 4])
        frame = starlink.Ast.Frame(2)
        mapping = starlink.Ast.ZoomMap(2, 2.0)
        region = box.mapregion(mapping, frame)
        lbnd, ubnd = region.getregionbounds()
        self.assertEqual(lbnd[0], 0)
        self.assertEqual(ubnd[0], 6)
        self.assertEqual(lbnd[1], 0)
        self.assertEqual(ubnd[1], 8)

    def test_mask(self):
        box = starlink.Ast.Box(starlink.Ast.Frame(2), 1, [-0.5, -0.5], [5.5, 4.5])
        data = np.full((10, 15), 7, dtype=int)
        map = starlink.Ast.UnitMap(2)

        # lbnd/ubnd are given as (col,row) (F77 order). This may seem odd in
        # python, but then the same is done when using AST from C.
        nmasked = box.mask(map, True, [-3, 2], [11, 11], data, 0)
        self.assertEqual(nmasked, 18)
        self.assertEqual(data[0, 2], 7)
        self.assertEqual(data[0, 3], 0)
        self.assertEqual(data[2, 2], 7)
        self.assertEqual(data[2, 3], 0)
        self.assertEqual(data[3, 2], 7)
        self.assertEqual(data[3, 3], 7)
        self.assertEqual(data[0, 8], 0)
        self.assertEqual(data[0, 9], 7)
        self.assertEqual(data[2, 8], 0)
        self.assertEqual(data[2, 9], 7)
        self.assertEqual(data[3, 8], 7)
        self.assertEqual(data[3, 9], 7)

    def test_Circle(self):
        circle = starlink.Ast.Circle(starlink.Ast.Frame(2), 0, [0, 0], [3, 4])
        self.assertIsInstance(circle, starlink.Ast.Circle)
        self.assertIsInstance(circle, starlink.Ast.Region)
        self.assertIsInstance(circle, starlink.Ast.Frame)
        self.assertIsInstance(circle.getregionframe(), starlink.Ast.Frame)
        testcircle = starlink.Ast.Circle(starlink.Ast.Frame(2), 1, [0, 0], 5)
        overlap = circle.overlap(testcircle)
        self.assertEqual(overlap, 5)
        centre, radius, p1 = circle.circlepars()
        self.assertEqual(centre[0], 0)
        self.assertEqual(centre[1], 0)
        self.assertEqual(radius, 5)
        self.assertEqual(p1[0], 3)
        self.assertEqual(p1[1], 4)

        self.assertTrue(testcircle.pointinregion([4.5, 0.0]))
        self.assertFalse(testcircle.pointinregion([5.5, 0.0]))

    def test_Ellipse(self):
        ell = starlink.Ast.Ellipse(starlink.Ast.Frame(2), 0, [0, 0], [3, 4], [2, 3])
        self.assertIsInstance(ell, starlink.Ast.Ellipse)
        self.assertIsInstance(ell, starlink.Ast.Region)
        self.assertIsInstance(ell, starlink.Ast.Frame)
        centre, a, b, angle, p1, p2 = ell.ellipsepars()
        self.assertEqual(centre[0], 0)
        self.assertEqual(centre[1], 0)
        self.assertEqual(a, 5)
        self.assertAlmostEqual(b, 0.28819520885211775)
        self.assertAlmostEqual(angle, 0.6435011087932844)
        self.assertEqual(p1[0], 3)
        self.assertEqual(p1[1], 4)
        self.assertAlmostEqual(p2[0], 0.23055617)
        self.assertAlmostEqual(p2[1], -0.17291713)

    def test_NullRegion(self):
        null = starlink.Ast.NullRegion(starlink.Ast.Frame(2))
        self.assertIsInstance(null, starlink.Ast.NullRegion)
        self.assertIsInstance(null, starlink.Ast.Region)
        self.assertFalse(null.Negated)

    def test_Interval(self):
        interval = starlink.Ast.Interval(starlink.Ast.Frame(2), [1, 2], [5, 10])
        self.assertIsInstance(interval, starlink.Ast.Interval)
        self.assertIsInstance(interval, starlink.Ast.Region)

    def test_CmpRegion(self):
        circle = starlink.Ast.Circle(starlink.Ast.Frame(2), 0, [0, 0], [3, 4])
        box = starlink.Ast.Box(starlink.Ast.Frame(2), 1, [0, 0], [3, 4])
        cmp = starlink.Ast.CmpRegion(circle, box, starlink.Ast.AND)
        self.assertIsInstance(cmp, starlink.Ast.CmpRegion)
        self.assertIsInstance(cmp, starlink.Ast.Region)

    def test_Prism(self):
        circle = starlink.Ast.Circle(starlink.Ast.Frame(2), 0, [0, 0], [3, 4])
        interval = starlink.Ast.Interval(starlink.Ast.Frame(1), [6], [100])
        prism = starlink.Ast.Prism(circle, interval)
        self.assertIsInstance(prism, starlink.Ast.Prism)
        self.assertIsInstance(prism, starlink.Ast.Region)

    def test_Channel(self):
        channel = starlink.Ast.Channel()
        self.assertIsInstance(channel, starlink.Ast.Object)
        self.assertIsInstance(channel, starlink.Ast.Channel)
        self.assertTrue(channel.isachannel())
        self.assertTrue(channel.isaobject())
        zoommap = starlink.Ast.ZoomMap(2, 0.1, "ID=Hello there")
        channel.SinkFile = "fred.txt"
        n = channel.write(zoommap)
        self.assertEqual(n, 1)
        channel.SourceFile = "fred.txt"
        with self.assertRaises(starlink.Ast.RDERR):
            obj = channel.read()
        channel.SinkFile = None
        channel.SourceFile = "fred.txt"
        obj = channel.read()
        channel.SinkFile = "fred2.txt"
        channel.write(obj)
        channel.SinkFile = None
        channel.SourceFile = None
        self.assertTrue(filecmp.cmp("fred.txt", "fred2.txt", shallow=False))
        os.remove("fred.txt")
        os.remove("fred2.txt")

    def test_Channel_short_sequence_strings(self):
        # Exercise the sequence source callback with empty, escaped and
        # one-character strings as well as ordinary parser input.
        for text in ("", "\n"):
            with self.subTest(text=text):
                self.assertIsNone(starlink.Ast.Channel([text]).read())
        for text in ("x", "x\n", "x\r\n", "'", "xy", "\\", "\\\\"):
            with self.subTest(text=text):
                with self.assertRaises(starlink.Ast.BADIN):
                    starlink.Ast.Channel([text]).read()

        class ShortStr:
            def __init__(self, text):
                self.text = text

            def __str__(self):
                return self.text

        self.assertIsNone(starlink.Ast.Channel([ShortStr("")]).read())
        for text in ("'", '"'):
            with self.subTest(str_text=text):
                with self.assertRaises(starlink.Ast.BADIN):
                    starlink.Ast.Channel([ShortStr(text)]).read()

        with self.assertRaises(UnicodeDecodeError):
            starlink.Ast.Channel([b"\xe9"]).read()
        card = "NAXIS1  =                  100"
        for item in (card.encode("ascii"), bytearray(card, "ascii")):
            with self.subTest(item=item):
                cards = [c.rstrip() for c in starlink.Ast.FitsChan([item])]
                self.assertEqual(cards, [card])
        with self.assertRaises(ValueError):
            starlink.Ast.Channel(["a\0b"]).read()
        with self.assertRaises(starlink.Ast.BADIN):
            starlink.Ast.Channel([42]).read()

    def test_Channel_sequence_round_trip(self):
        class Line:
            def __init__(self, text):
                self.text = text

            def __str__(self):
                return self.text

        class BytesSource:
            def __init__(self, lines):
                self.lines = [line.encode("ascii") for line in lines]

            def astsource(self):
                return self.lines.pop(0) if self.lines else None

        stream = TextStream()
        original = starlink.Ast.ZoomMap(2, 0.1, "ID=a\\b 'q' \"d\"")
        self.assertEqual(starlink.Ast.Channel(stream, stream).write(original), 1)
        lines = list(stream.get())
        self.assertTrue(any("\t" in line for line in lines))
        sources = {
            "list": lines,
            "newline": [line + "\n" for line in lines],
            "crlf": [line + "\r\n" for line in lines],
            "objects": tuple(Line(line) for line in lines),
            "numpy": [np.str_(line) for line in lines],
            "bytes": [line.encode("ascii") for line in lines],
            "bytearray": [bytearray(line, "ascii") for line in lines],
            "astsource bytes": BytesSource(lines),
        }
        for label, source in sources.items():
            with self.subTest(source=label):
                restored = starlink.Ast.Channel(source).read()
                self.assertIsInstance(restored, starlink.Ast.ZoomMap)
                self.assertEqual(restored.ID, original.ID)
                self.assertAlmostEqual(restored.Zoom, 0.1)

    def test_Channel_sequence_errors(self):
        class RaisingGetItem:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                raise KeyError("boom")

        class RaisingLen:
            def __len__(self):
                raise RuntimeError("boom")

            def __getitem__(self, index):
                return "x"

        class RaisingStr:
            def __str__(self):
                raise ValueError("boom")

        with self.assertRaises(KeyError):
            starlink.Ast.Channel(RaisingGetItem()).read()
        with self.assertRaises(RuntimeError):
            starlink.Ast.Channel(RaisingLen()).read()
        with self.assertRaises(ValueError):
            starlink.Ast.Channel([RaisingStr()]).read()
        with self.assertRaisesRegex(TypeError, "ASCII"):
            starlink.Ast.Channel(["é"]).read()
        with self.assertRaises(KeyError):
            list(starlink.Ast.FitsChan(RaisingGetItem()))

        # An item that cannot be read is consumed, so the next read starts
        # with the item that follows it.
        channel = starlink.Ast.Channel([RaisingStr(), "Begin ZoomMap", "Zoom = 2", "End ZoomMap"])
        with self.assertRaises(ValueError):
            channel.read()
        self.assertIsInstance(channel.read(), starlink.Ast.ZoomMap)

        # A string or bytes object is a line of text, not a sequence of lines.
        for source in ("NAXIS1  = 1", b"NAXIS1  = 1", bytearray(b"NAXIS1  = 1")):
            with self.subTest(source=source):
                with self.assertRaises(TypeError):
                    starlink.Ast.FitsChan(source)
                with self.assertRaises(TypeError):
                    starlink.Ast.Channel(source)

    def test_Channel_astsource_errors(self):
        class RaisingSource:
            def astsource(self):
                raise ValueError("boom")

        class ReturningSource:
            def __init__(self, value):
                self.value = value

            def astsource(self):
                return self.value

        with self.assertRaises(ValueError):
            starlink.Ast.Channel(RaisingSource()).read()
        with self.assertRaisesRegex(TypeError, "not a string"):
            starlink.Ast.Channel(ReturningSource(42)).read()
        with self.assertRaisesRegex(TypeError, "ASCII"):
            starlink.Ast.Channel(ReturningSource("é")).read()

        # A FitsChan reads its source on first use, not on construction.
        fc = starlink.Ast.FitsChan(RaisingSource())
        with self.assertRaises(ValueError):
            fc.readfits()

        # A failed copy leaves AST able to create further objects.
        fc = starlink.Ast.FitsChan(RaisingSource())
        with self.assertRaises(ValueError):
            copy.deepcopy(fc)
        self.assertIsInstance(starlink.Ast.ZoomMap(2, 0.1), starlink.Ast.ZoomMap)

        # The failure being guarded against in findfits is a crash inside
        # AST, so the call is made in a separate process.
        code = (
            "import starlink.Ast\n"
            "class RaisingSource:\n"
            "    def astsource(self):\n"
            "        raise ValueError('boom')\n"
            "fc = starlink.Ast.FitsChan(RaisingSource())\n"
            "try:\n"
            "    fc.findfits('NAXIS1', False)\n"
            "except ValueError:\n"
            "    print('ValueError')\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, "ValueError"))

        # The same applies to next() when it is the first use of the FitsChan.
        code = (
            "import starlink.Ast\n"
            "class RaisingSource:\n"
            "    def astsource(self):\n"
            "        raise ValueError('boom')\n"
            "for source in (RaisingSource(), ['COMMENT caf\\xe9']):\n"
            "    try:\n"
            "        next(starlink.Ast.FitsChan(source))\n"
            "    except (ValueError, TypeError) as e:\n"
            "        print(type(e).__name__)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual((result.returncode, result.stdout.split()), (0, ["ValueError", "TypeError"]))

        # next() ends the iteration only when the cards have run out.
        fc = starlink.Ast.FitsChan(["NAXIS1  =                  100"])
        self.assertEqual(next(fc).rstrip(), "NAXIS1  =                  100")
        with self.assertRaises(StopIteration):
            next(fc)

        # An exception that is already being raised when a FitsChan is
        # destroyed is not replaced by one from its source.
        def consume(fitschan, value):
            return value

        zero = 0
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda info: unraisable.append(type(info.exc_value))
        try:
            with self.assertRaises(ZeroDivisionError):
                consume(starlink.Ast.FitsChan(RaisingSource()), 1 / zero)
        finally:
            sys.unraisablehook = old_hook
        self.assertEqual(unraisable, [ValueError])

        # A FitsChan that is destroyed unread calls its source during
        # destruction. The failure must be reported as unraisable.
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda info: unraisable.append(type(info.exc_value))
        try:
            fc = starlink.Ast.FitsChan(RaisingSource())
            del fc
        finally:
            sys.unraisablehook = old_hook
        self.assertEqual(unraisable, [ValueError])

    def test_Channel_astsink_errors(self):
        class RaisingSink:
            def __init__(self):
                self.calls = 0

            def astsink(self, text):
                self.calls += 1
                raise ValueError("boom")

        # Writing stops at the first failure of the sink.
        sink = RaisingSink()
        channel = starlink.Ast.Channel(None, sink)
        raised, pending = outcome(lambda: channel.write(starlink.Ast.ZoomMap(2, 0.1)))
        self.assertIsNone(pending)
        self.assertIsInstance(raised, ValueError)
        self.assertEqual(sink.calls, 1)

        sink = RaisingSink()
        fc = starlink.Ast.FitsChan(None, sink)
        fc["KEY1"] = 1
        fc["KEY2"] = 2
        raised, pending = outcome(fc.writefits)
        self.assertIsNone(pending)
        self.assertIsInstance(raised, ValueError)
        self.assertEqual(sink.calls, 1)

        # A FitsChan that still holds cards writes them to its sink when it
        # is destroyed. The failure must be reported as unraisable.
        sink = RaisingSink()
        unraisable = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda info: unraisable.append(type(info.exc_value))
        try:
            fc = starlink.Ast.FitsChan(None, sink)
            fc["KEY1"] = 1
            fc["KEY2"] = 2
            del fc
        finally:
            sys.unraisablehook = old_hook
        self.assertEqual(unraisable, [ValueError])
        self.assertEqual(sink.calls, 1)

        # The report names the object whose method failed, which is the
        # sink even if the FitsChan also has a source.
        sink = RaisingSink()
        objects = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = lambda info: objects.append(info.object)
        try:
            fc = starlink.Ast.FitsChan(["NAXIS1  =                  100"], sink)
            del fc
        finally:
            sys.unraisablehook = old_hook
        self.assertEqual(len(objects), 1)
        self.assertIs(objects[0], sink)

    def test_FitsChan_failing_source_access(self):
        class RaisingSource:
            def astsource(self):
                raise ValueError("boom")

        # Each of these is the first use of the FitsChan, so reads the source.
        accessors = {
            "Ncard": lambda fc: fc.Ncard,
            "Encoding": lambda fc: fc.Encoding,
            "CDMatrix": lambda fc: fc.CDMatrix,
            "str": str,
            "repr": repr,
            "hasattribute": lambda fc: fc.hasattribute("Ncard"),
            "index": lambda fc: fc[0],
            "keys": lambda fc: fc.keys(),
        }
        for name, accessor in accessors.items():
            with self.subTest(accessor=name):
                fc = starlink.Ast.FitsChan(RaisingSource())
                raised, pending = outcome(lambda fc=fc, accessor=accessor: accessor(fc))
                self.assertIsNone(pending)
                self.assertIsInstance(raised, ValueError)

    def test_attribute_getter_references(self):
        # The value returned by a getter is owned only by the caller.
        value = starlink.Ast.ZoomMap(2, 1.5).Zoom
        expected = float("1.5")
        self.assertEqual(value, expected)
        self.assertEqual(sys.getrefcount(value), sys.getrefcount(expected))

        value = starlink.Ast.FitsChan().Encoding
        expected = "".join(["NAT", "IVE"])
        self.assertEqual(value, expected)
        self.assertEqual(sys.getrefcount(value), sys.getrefcount(expected))

        plot = starlink.Ast.Plot(None, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], DummyGrf())
        plot.Colour_Title = "green"
        value = plot.Colour_Title
        expected = "".join(["gre", "en"])
        self.assertEqual(value, expected)
        self.assertEqual(sys.getrefcount(value), sys.getrefcount(expected))

    def test_Plot_colour_getter_errors(self):
        class RaisingGrf(DummyGrf):
            def IntToCol(self, col):
                raise ValueError("boom")

        plot = starlink.Ast.Plot(None, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], RaisingGrf())
        raised, pending = outcome(lambda: plot.Colour_Title)
        self.assertIsNone(pending)
        self.assertIsInstance(raised, ValueError)

        # A colour name that is not a string is not kept alive by the getter.
        name = ("not", "a", "string")

        class TupleGrf(DummyGrf):
            def IntToCol(self, col):
                return name

        plot = starlink.Ast.Plot(None, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], TupleGrf())
        references = sys.getrefcount(name)
        outcome(lambda: plot.Colour_Title)
        self.assertEqual(sys.getrefcount(name), references)

    def test_Channel_no_warnings_or_tables(self):
        self.assertIsNone(starlink.Ast.Channel().warnings())
        self.assertIsNone(starlink.Ast.FitsChan().warnings())
        self.assertIsNone(starlink.Ast.FitsChan().gettables())

        channel = starlink.Ast.Channel(["Begin ZoomMap", "Zoom = 2", "Fred = 3", "End ZoomMap"])
        channel.ReportLevel = 3
        self.assertIsInstance(channel.read(), starlink.Ast.ZoomMap)
        warnings = channel.warnings()
        self.assertIsInstance(warnings, starlink.Ast.KeyMap)
        self.assertIn("fred", warnings["Warning_1"])

    def test_FitsChan_sequence_long_items(self):
        class Image:
            def __init__(self, text):
                self.text = text

            def __str__(self):
                return self.text

        first = "LONGSTR = '" + "x" * 67 + "&'"
        second = "CONTINUE  '" + "x" * 33 + "'"
        naxis1 = "NAXIS1  =                  100"
        naxis2 = "NAXIS2  =                  200"
        self.assertEqual(len(first), 80)
        source = [Image(first + second.ljust(80)), naxis1.ljust(80) + "  \n", naxis2]
        cards = [card.rstrip() for card in starlink.Ast.FitsChan(source)]
        self.assertEqual(cards, [first, second, naxis1, naxis2])

        # An item is converted to text once, however many cards it holds.
        class CountedImage(Image):
            calls = 0

            def __str__(self):
                CountedImage.calls += 1
                return self.text

        source = [CountedImage(naxis1.ljust(80) + naxis2.ljust(80) + naxis1.ljust(80))]
        cards = [card.rstrip() for card in starlink.Ast.FitsChan(source)]
        self.assertEqual(cards, [naxis1, naxis2, naxis1])
        self.assertEqual(CountedImage.calls, 1)

    def test_FitsChan_sequence_item_lengths(self):
        card = "NAXIS1  =                  100 / " + "a very long comment " * 4
        self.assertEqual(len(card), 113)
        blank = " " * 80
        naxis2 = "NAXIS2  =                  200"
        long_card = ("NAXIS1  =                  100 / " + "a very long comment " * 10)[:160]
        self.assertEqual(long_card[80:88], "long com")
        cases = {
            # A line that is not a whole number of cards is one card.
            "over-length line": ([card, naxis2], [card[:80].rstrip(), naxis2]),
            # So is a line whose second card length has no keyword field.
            "two card lengths": ([long_card, naxis2], [long_card[:80].rstrip(), naxis2]),
            "card and tab": ([naxis2.ljust(80) + "\t", naxis2], [naxis2, naxis2]),
            "exact card": ([naxis2.ljust(80), naxis2], [naxis2, naxis2]),
            "blank card": ([naxis2, blank, naxis2], [naxis2, "", naxis2]),
            "two cards": ([naxis2.ljust(80) + naxis2.ljust(80)], [naxis2, naxis2]),
            "two cards as bytes": ([(naxis2.ljust(80) * 2).encode("ascii")], [naxis2, naxis2]),
            "trailing blank card": ([naxis2.ljust(80) + blank, naxis2], [naxis2, "", naxis2]),
            "blank card in item": ([naxis2.ljust(80) + blank + naxis2.ljust(80)], [naxis2, "", naxis2]),
        }
        for label, (source, expected) in cases.items():
            with self.subTest(case=label):
                cards = [c.rstrip() for c in starlink.Ast.FitsChan(source)]
                self.assertEqual(cards, expected)

    def test_FitsChan_findfits_no_match(self):
        # No card is returned when the search fails.
        fc = starlink.Ast.FitsChan(["NAXIS1  =                  100"])
        self.assertEqual(fc.findfits("NAXIS2", False), (False, ""))
        fc.clear("Card")
        self.assertTrue(fc.findfits("%f", True)[0])
        for _ in range(4):
            self.assertEqual(fc.findfits("%f", True), (False, ""))

    def test_FitsChan_from_astropy_cards(self):
        try:
            from astropy.io import fits
        except ImportError:
            raise self.skipTest("astropy required for Card test") from None
        header = fits.Header()
        header["NAXIS1"] = (100, "length of axis")
        header["OBJECT"] = ("O'Neil \\ back", "name")
        header["LONGSTR"] = "x" * 100
        header["NAXIS2"] = 200
        expected = []
        for card in header.cards:
            image = str(card)
            expected.extend(image[i : i + 80].rstrip() for i in range(0, len(image), 80))
        cards = [card.rstrip() for card in starlink.Ast.FitsChan(header.cards)]
        self.assertEqual(cards, expected)

    def test_MyChannel(self):
        ss = DummyStream()
        with self.assertRaises(TypeError):
            channel = starlink.Ast.Channel(ss, ss)
        ss = TextStream()
        channel = starlink.Ast.Channel(ss, ss)
        zoommap = starlink.Ast.ZoomMap(2, 0.1, "ID=Hello there")
        n = channel.write(zoommap)
        self.assertEqual(n, 1)
        a = ss.get()
        obj = channel.read()
        ss.reset_sink()
        ss.reset_source()
        n = channel.write(obj)
        self.assertEqual(n, 1)
        b = ss.get()
        self.assertEqual(a, b)

    def test_FitsChan(self):
        mycards = (
            "NAXIS1  =                  200                                                  ",
            "NAXIS2  =                  200                                                  ",
            "CTYPE1  = 'RA--TAN '                                                            ",
            "CTYPE2  = 'DEC-TAN '                                                            ",
            "CRPIX1  =                  100                                                  ",
            "CRPIX2  =                  100                                                  ",
            "CDELT1  =                0.001                                                  ",
            "CDELT2  =                0.001                                                  ",
            "CRVAL1  =                    0                                                  ",
            "CRVAL2  =                    0                                                  ",
        )

        fc = starlink.Ast.FitsChan(mycards)
        self.assertIsInstance(fc, starlink.Ast.Object)
        self.assertEqual(fc["CRVAL1"], 0.0)
        self.assertEqual(len(fc), 10)
        keywords = fc.keys()
        self.assertEqual(len(keywords), 10)
        self.assertEqual(keywords[0], "NAXIS1")
        self.assertEqual(keywords[4], "CRPIX1")
        self.assertEqual(keywords[9], "CRVAL2")

        fc = starlink.Ast.FitsChan()
        self.assertIsInstance(fc, starlink.Ast.Object)
        self.assertIsInstance(fc, starlink.Ast.Channel)
        self.assertIsInstance(fc, starlink.Ast.FitsChan)
        self.assertTrue(fc.isafitschan())
        self.assertTrue(fc.isachannel())
        self.assertTrue(fc.isaobject())

        fc.setfitsI("FRED", 99, "Hello there", True)
        there, value = fc.getfitsI("FRED")
        self.assertTrue(there)
        self.assertEqual(value, 99)
        there, value = fc.getfitsS("FRED")
        self.assertTrue(there)
        self.assertEqual(value, "99")
        fc.setfitsF("FRED1", 99.9, "Hello there", True)
        there, value = fc.getfitsS("FRED1")
        self.assertTrue(there)
        self.assertEqual(value, "99.9")
        fc.setfitsCF("FRED2", (99.9, 99.8), "Hello there", True)
        there, (real, imag) = fc.getfitsCF("FRED2")
        self.assertTrue(there)
        self.assertEqual(real, 99.9)
        self.assertEqual(imag, 99.8)
        fc.setfitsCI("FRED3", (99, 98), "Hello there", True)
        there, value = fc.getfitsS("FRED3")
        self.assertTrue(there)
        self.assertEqual(value, "99 98")
        fc.setfitsS("FRED4", "-12", "Hello there", True)
        there, value = fc.getfitsI("FRED4")
        self.assertTrue(there)
        self.assertEqual(value, -12)
        fc.emptyfits()
        self.assertEqual(fc.Ncard, 0)

        cards = (
            "CRVAL1  = 0                                                                     "
            "CRVAL2  = 0                                                                     "
        )
        fc.putcards(cards)
        self.assertEqual(fc.Card, 1)
        fc.set("Card=10")
        self.assertEqual(fc.Card, 3)
        fc.Card = None
        self.assertEqual(fc.Card, 1)

        for card in mycards[0:8]:
            fc.putfits(card, False)

        self.assertEqual(fc.Ncard, 10)
        self.assertEqual(fc.Card, 9)
        self.assertEqual(fc.Encoding, "FITS-WCS")
        there, card = fc.findfits("%f", False)
        self.assertTrue(there)
        self.assertEqual(
            card,
            "CRVAL1  =                    0                                                  ",
        )
        fc.delfits()
        self.assertEqual(fc.Ncard, 9)
        self.assertEqual(fc.Card, 9)
        there, card = fc.findfits("%f", False)
        self.assertTrue(there)
        self.assertEqual(
            card,
            "CRVAL2  =                    0                                                  ",
        )
        fc.putfits("CRVAL1  = 0", False)
        self.assertEqual(fc.Ncard, 10)
        self.assertEqual(fc.Card, 10)
        there, card = fc.findfits("%f", False)
        self.assertTrue(there)
        self.assertEqual(
            card,
            "CRVAL2  =                    0                                                  ",
        )

        for cards in zip(fc, mycards, strict=True):
            self.assertEqual(cards[0], cards[1])

        obj = fc.read()
        self.assertIsInstance(obj, starlink.Ast.FrameSet)
        self.assertTrue(obj.isaframeset())

        with self.assertRaises(TypeError):
            fc = starlink.Ast.FitsChan("Encoding=FITS-WCS")

        fc = starlink.Ast.FitsChan(None, None, "Encoding=FITS-WCS")

        n = fc.write(obj)
        self.assertEqual(n, 1)
        fc.Card = None

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "WCSAXES =                    2 / Number of WCS axes")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CRPIX1  =                100.0 / Reference pixel on axis 1")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CRPIX2  =                100.0 / Reference pixel on axis 2")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CRVAL1  =                  0.0 / Value at ref. pixel on axis 1")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CRVAL2  =                  0.0 / Value at ref. pixel on axis 2")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CTYPE1  = 'RA---TAN'           / Type of co-ordinate on axis 1")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CTYPE2  = 'DEC--TAN'           / Type of co-ordinate on axis 2")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CDELT1  =                0.001 / Pixel size on axis 1")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "CDELT2  =                0.001 / Pixel size on axis 2")

        there, card = fc.findfits("%f", True)
        card = card.rstrip()
        self.assertTrue(there)
        self.assertEqual(card, "RADESYS = 'ICRS    '           / Reference frame for RA/DEC values")

        ss = TextStream()
        fc = starlink.Ast.FitsChan(ss, ss, "Encoding=FITS-WCS")
        n = fc.write(obj)
        self.assertEqual(n, 1)
        fc.writefits()
        a = ss.get()
        fc.readfits()
        obj = fc.read()
        ss.reset_sink()
        ss.reset_source()
        n = fc.write(obj)
        self.assertEqual(n, 1)
        fc = None
        b = ss.get()
        self.assertEqual(a, b)

    def test_FitsChan_AsMapping(self):
        fc = starlink.Ast.FitsChan()
        fc["NAXIS1"] = 200
        fc["NAXIS2"] = 200
        fc["CTYPE1"] = "RA--TAN "
        fc["CTYPE2"] = "DEC-TAN "
        fc["CRPIX1"] = 100
        fc["CRPIX2"] = 100
        fc["CDELT1"] = 0.001
        fc["CDELT2"] = 0.001
        fc["CRVAL1"] = 0
        fc["CRVAL2"] = 0

        self.assertTrue("NAXIS1" in fc)

        self.assertEqual(len(fc), 10)
        self.assertEqual(
            fc[2],
            "CTYPE1  = 'RA--TAN '                                                            ",
        )
        obj = fc.read()
        self.assertIsInstance(obj, starlink.Ast.FrameSet)
        self.assertEqual(len(fc), 2)

        with self.assertRaises(KeyError):
            fc["CRVAL1"]

        self.assertEqual(fc["NAXIS1"], 200)
        fc["NAXIS2"] = None
        self.assertEqual(len(fc), 1)
        fc["NAXIS2"] = "This is a string"
        self.assertEqual(len(fc), 2)
        self.assertEqual(fc["NAXIS2"], "This is a string")
        fc.setfitsI("NAXIS2", -12, "Hello there", False)
        self.assertEqual(fc.Ncard, 3)
        self.assertEqual(fc.Nkey, 2)
        self.assertEqual(len(fc), 2)
        self.assertEqual(fc["NAXIS2"][0], -12)
        self.assertEqual(fc["NAXIS2"][1], "This is a string")
        fc["NAXIS2"] = 1000
        self.assertEqual(fc["NAXIS2"], 1000)
        self.assertEqual(fc.Ncard, 2)
        self.assertEqual(fc.Nkey, 2)
        self.assertEqual(len(fc), 2)

        fc[100] = "CTYPE1  = 'RA--TAN '                                                            "
        self.assertEqual(
            fc[2],
            "CTYPE1  = 'RA--TAN '                                                            ",
        )
        self.assertEqual(fc.Ncard, 3)
        self.assertEqual(fc.Nkey, 3)
        self.assertEqual(len(fc), 3)

        fc[0] = "NEWKEY  = 123.456"
        self.assertEqual(
            fc[0],
            "NEWKEY  =              123.456                                                  ",
        )
        self.assertEqual(fc.Ncard, 3)
        self.assertEqual(fc.Nkey, 3)
        self.assertEqual(len(fc), 3)

    def test_StcsChan(self):
        ss = TextStream()
        ch = starlink.Ast.StcsChan(ss, ss, "ReportLevel=3")
        self.assertIsInstance(ch, starlink.Ast.Object)
        self.assertIsInstance(ch, starlink.Ast.Channel)
        self.assertIsInstance(ch, starlink.Ast.StcsChan)
        self.assertTrue(ch.isastcschan())
        self.assertTrue(ch.isachannel())
        self.assertTrue(ch.isaobject())
        ss.astsink("StartTime 1900-01-01 Circle ICRS 148.9 69.1 2.0")
        ss.astsink("SpeCtralInterval 4000 7000 unit Angstrom")
        obj = ch.read()
        self.assertIsInstance(obj, starlink.Ast.Prism)
        self.assertEqual(obj.Class, "Prism")
        self.assertEqual(obj.Naxes, 4)
        lbnd, ubnd = obj.getregionbounds()
        self.assertEqual(ubnd[0], sys.float_info.max)
        self.assertAlmostEqual(lbnd[1], 2.50080939227851)
        self.assertAlmostEqual(ubnd[1], 2.6967811201606)
        self.assertAlmostEqual(lbnd[2], 1.171115928088195)
        self.assertAlmostEqual(ubnd[2], 1.24091013301998)
        self.assertEqual(lbnd[3], 4000.0)
        self.assertEqual(ubnd[3], 7000.0)

    def test_YamlChan(self):
        ch = starlink.Ast.YamlChan()
        self.assertIsInstance(ch, starlink.Ast.Object)
        self.assertIsInstance(ch, starlink.Ast.Channel)
        self.assertIsInstance(ch, starlink.Ast.YamlChan)
        self.assertTrue(ch.isayamlchan())
        self.assertTrue(ch.isachannel())
        self.assertTrue(ch.isaobject())

        f1 = starlink.Ast.Frame(2, "Domain=PIXEL")
        frameset = starlink.Ast.FrameSet(f1)
        zoommap = starlink.Ast.ZoomMap(2, 0.01, "Ident=Hello there")
        f2 = starlink.Ast.SkyFrame("System=ICRS")
        frameset.addframe(starlink.Ast.BASE, zoommap, f2)

        ch.SinkFile = "fred.asdf"
        try:
            n = ch.write(frameset)
        except starlink.Ast.NOYAML:
            raise self.skipTest("No YAML support available") from None
        self.assertEqual(n, 1)
        ch.SourceFile = "fred.asdf"
        with self.assertRaises(starlink.Ast.RDERR):
            obj = ch.read()
        ch.SinkFile = None
        ch.SourceFile = "fred.asdf"
        obj = ch.read()
        ch.SinkFile = "fred2.asdf"
        ch.write(obj)
        ch.SinkFile = None
        ch.SourceFile = None
        self.assertTrue(filecmp.cmp("fred.asdf", "fred2.asdf", shallow=False))
        os.remove("fred.asdf")
        os.remove("fred2.asdf")

    def test_KeyMap(self):
        with self.assertRaises(starlink.Ast.BADAT):
            km = starlink.Ast.KeyMap("ReportLevel=3")

        km = starlink.Ast.KeyMap("KeyCase=0")
        self.assertIsInstance(km, starlink.Ast.Object)
        self.assertIsInstance(km, starlink.Ast.KeyMap)
        self.assertTrue(km.isakeymap())
        self.assertTrue(km.isaobject())
        self.assertEqual(len(km), 0)
        km["Hello"] = "fred"
        self.assertEqual(len(km), 1)
        self.assertEqual(km["hELlo"], "fred")
        km["Hello"] = None
        self.assertEqual(len(km), 0)
        km["TTT"] = (1.2, 3, 4.5)
        self.assertEqual(len(km), 1)
        self.assertEqual(km["ttt"], (1.2, 3, 4.5))
        km["SS"] = "hello"
        self.assertEqual(len(km), 2)

        self.assertEqual(km[0], ("TTT", (1.2, 3.0, 4.5)))
        self.assertEqual(km[1], ("SS", "hello"))
        self.assertTrue("SS" in km)

        i = 0
        for entry in km:
            self.assertEqual(entry, km[i])
            i += 1

        km[0] = None
        self.assertEqual(len(km), 1)
        self.assertEqual(km[0], ("SS", "hello"))
        km[0] = "Goofbye"
        self.assertEqual(km[0], ("SS", "Goofbye"))
        with self.assertRaises(starlink.Ast.MPIND):
            km[1] = "Nooooooo"

    def test_Plot(self):
        with self.assertRaises(TypeError):
            plot = starlink.Ast.Plot(None, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], TextStream())
        mygrf = DummyGrf()
        plot = starlink.Ast.Plot(None, [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], mygrf)
        self.assertIsInstance(plot, starlink.Ast.Object)
        self.assertIsInstance(plot, starlink.Ast.Mapping)
        self.assertIsInstance(plot, starlink.Ast.Frame)
        self.assertIsInstance(plot, starlink.Ast.FrameSet)
        self.assertIsInstance(plot, starlink.Ast.Plot)
        self.assertTrue(plot.isaplot())
        self.assertTrue(plot.isaframeset())
        self.assertTrue(plot.isaframe())
        self.assertTrue(plot.isamapping())
        self.assertTrue(plot.isaobject())

        self.assertEqual(plot.Tol, 0.01)
        plot.Tol = 0.5
        self.assertEqual(plot.Tol, 0.5)

        plot.Colour_Title = "red"
        self.assertEqual(plot.Colour_Title, "red")
        plot.Colour_Title = 1
        self.assertEqual(plot.Colour_Title, "blue")
        plot.Colour_Title = 5
        self.assertEqual(plot.Colour_Title, 5)

        self.assertEqual(plot.Colour_Border, "blue")
        plot.Colour_Border = 5
        self.assertEqual(plot.Colour_Border, 5)
        plot.Colour_Border = 2
        self.assertEqual(plot.Colour_Border, "green")

        plot.border()

        self.assertAlmostEqual(
            mygrf.linex,
            [
                0.0,
                0.071428574621677399,
                0.1428571492433548,
                0.2142857164144516,
                0.28571429848670959,
                0.3571428656578064,
                0.4285714328289032,
                0.5,
                0.57142859697341919,
                0.6428571343421936,
                0.71428573131561279,
                0.78571426868438721,
                0.8571428656578064,
                0.92857140302658081,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.92857140302658081,
                0.8571428656578064,
                0.78571426868438721,
                0.71428573131561279,
                0.6428571343421936,
                0.57142859697341919,
                0.5,
                0.4285714328289032,
                0.3571428656578064,
                0.28571429848670959,
                0.2142857164144516,
                0.1428571492433548,
                0.071428574621677399,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
        )
        self.assertAlmostEqual(
            mygrf.liney,
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.071428574621677399,
                0.1428571492433548,
                0.2142857164144516,
                0.28571429848670959,
                0.3571428656578064,
                0.4285714328289032,
                0.5,
                0.57142859697341919,
                0.6428571343421936,
                0.71428573131561279,
                0.78571426868438721,
                0.8571428656578064,
                0.92857140302658081,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.92857140302658081,
                0.8571428656578064,
                0.78571426868438721,
                0.71428573131561279,
                0.6428571343421936,
                0.57142859697341919,
                0.5,
                0.4285714328289032,
                0.3571428656578064,
                0.28571429848670959,
                0.2142857164144516,
                0.1428571492433548,
                0.071428574621677399,
                0.0,
            ],
        )
        self.assertEqual(mygrf.nline, 57)
        self.assertEqual(mygrf.attr, [4, 4])
        self.assertAlmostEqual(mygrf.value, [2.0, 1.0])
        self.assertEqual(mygrf.prim, [1, 1])

        mygrf.Reset()
        plot.grid()
        self.assertEqual(
            mygrf.textt,
            ["0", "0.3", "0.6", "0.9", "0.4", "0.7", "1", "Axis 1", "Axis 2", "2-d coordinate system"],
        )
        self.assertEqual(mygrf.textj, ["TC", "TC", "TC", "TC", "CR", "CR", "CR", "TC", "BC", "BC"])
        self.assertEqual(mygrf.ntext, 10)

        mygrf.Reset()
        pin = np.array([[0.5, 1.0, 0.0], [0.5, 1.0, 0.5]])
        plot.polycurve(pin)
        self.assertEqual(mygrf.nline, 29)

        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0)
        self.assertAlmostEqual(lbnd[1], 0.5)
        self.assertAlmostEqual(ubnd[0], 1.0)
        self.assertAlmostEqual(ubnd[1], 1.0)

        plot.Tol = 0.0000001
        plot.clip(starlink.Ast.CURRENT, [0.1, 0.1], [0.9, 0.9])
        plot.polycurve(pin)
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.1)
        self.assertAlmostEqual(lbnd[1], 0.5)
        self.assertAlmostEqual(ubnd[0], 0.9)
        self.assertAlmostEqual(ubnd[1], 0.9)

        plot.curve([0.0, 0.0], [1.0, 1.0])
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.1)
        self.assertAlmostEqual(lbnd[1], 0.1)
        self.assertAlmostEqual(ubnd[0], 0.9)
        self.assertAlmostEqual(ubnd[1], 0.9)

        plot.clip(starlink.Ast.NOFRAME, [], [])
        plot.curve([0.0, 0.0], [1.0, 1.0])
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.0)
        self.assertAlmostEqual(lbnd[1], 0.0)
        self.assertAlmostEqual(ubnd[0], 1.0)
        self.assertAlmostEqual(ubnd[1], 1.0)

        xlut = starlink.Ast.LutMap([0, 1], 0, 1.0)
        ylut = starlink.Ast.LutMap([0, 0.5], 0, 1.0)
        xylut = starlink.Ast.CmpMap(xlut, ylut, False)
        pm = starlink.Ast.PermMap([1], [1, 1])
        map = starlink.Ast.CmpMap(pm, xylut, True)
        plot.gencurve(map)
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.0)
        self.assertAlmostEqual(lbnd[1], 0.0)
        self.assertAlmostEqual(ubnd[0], 1.0)
        self.assertAlmostEqual(ubnd[1], 0.5)

        plot.gridline(1, [0.5, 0.5], 0.5)
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.5)
        self.assertAlmostEqual(lbnd[1], 0.5)
        self.assertAlmostEqual(ubnd[0], 1.0)
        self.assertAlmostEqual(ubnd[1], 0.5)

        mygrf.Reset()
        plot.mark(pin, 1)
        lbnd, ubnd = plot.boundingbox()
        self.assertAlmostEqual(lbnd[0], 0.0)
        self.assertAlmostEqual(lbnd[1], 0.5)
        self.assertAlmostEqual(ubnd[0], 1.0)
        self.assertAlmostEqual(ubnd[1], 1.0)

        self.assertAlmostEqual(pin[0][0], mygrf.markx[0])
        self.assertAlmostEqual(pin[0][1], mygrf.markx[1])
        self.assertAlmostEqual(pin[0][2], mygrf.markx[2])
        self.assertAlmostEqual(pin[1][0], mygrf.marky[0])
        self.assertAlmostEqual(pin[1][1], mygrf.marky[1])
        self.assertAlmostEqual(pin[1][2], mygrf.marky[2])
        self.assertEqual(1, mygrf.markt[0])
        self.assertEqual(3, mygrf.nmark)

        mygrf.Reset()
        plot.text("Hello", [0.5, 0.5], [0.0, 1.0], "CC")
        self.assertEqual(mygrf.textt, ["Hello"])
        self.assertEqual(mygrf.textx, [0.5])
        self.assertEqual(mygrf.texty, [0.5])
        self.assertEqual(mygrf.textj, ["CC"])
        self.assertEqual(mygrf.ntext, 1)

        mygrf.Reset()
        circle = starlink.Ast.Circle(plot, 0, [0.5, 0.5], [0.5, 0.7])
        plot.regionoutline(circle)
        self.assertAlmostEqual(max(mygrf.linex), 0.7)
        self.assertAlmostEqual(min(mygrf.linex), 0.3)
        self.assertAlmostEqual(max(mygrf.liney), 0.7)
        self.assertAlmostEqual(min(mygrf.liney), 0.3)

    def test_MatrixMap(self):
        with self.assertRaises(ValueError):
            mm = starlink.Ast.MatrixMap([[[1.0]]])

        mm = starlink.Ast.MatrixMap([-1.0, 2.0])
        self.assertIsInstance(mm, starlink.Ast.Object)
        self.assertIsInstance(mm, starlink.Ast.Mapping)
        self.assertIsInstance(mm, starlink.Ast.MatrixMap)
        self.assertTrue(mm.isaobject())
        self.assertTrue(mm.isamapping())
        self.assertTrue(mm.isamatrixmap())
        self.assertEqual(mm.Nin, 2)
        self.assertEqual(mm.Nout, 2)
        pin = np.array([[1.0, 2.0, 3], [0.0, 1.0, 2]])
        pout = mm.tran(pin, False)
        self.assertAlmostEqual(pout[0][0], -1.0)
        self.assertAlmostEqual(pout[0][1], -2.0)
        self.assertAlmostEqual(pout[0][2], -3.0)
        self.assertAlmostEqual(pout[1][0], 0.0 / 2.0)
        self.assertAlmostEqual(pout[1][1], 1.0 / 2.0)
        self.assertAlmostEqual(pout[1][2], 2.0 / 2.0)

        mm = starlink.Ast.MatrixMap([[0.0, 1.0], [2.0, 3.0], [-1.0, -2.0]])
        self.assertTrue(mm.TranForward)
        self.assertFalse(mm.TranInverse)
        self.assertEqual(mm.Nout, 3)
        self.assertEqual(mm.Nin, 2)
        pout = mm.tran(pin, True)
        self.assertAlmostEqual(pout[0][0], 0.0)
        self.assertAlmostEqual(pout[0][1], 1.0)
        self.assertAlmostEqual(pout[0][2], 2.0)
        self.assertAlmostEqual(pout[1][0], 2.0)
        self.assertAlmostEqual(pout[1][1], 7.0)
        self.assertAlmostEqual(pout[1][2], 12.0)
        self.assertAlmostEqual(pout[2][0], -1.0)
        self.assertAlmostEqual(pout[2][1], -4.0)
        self.assertAlmostEqual(pout[2][2], -7.0)

    def test_PolyMap(self):
        pm = starlink.Ast.PolyMap([[1.2, 1.0, 2.0, 0.0], [-0.5, 1.0, 1.0, 1.0], [1.0, 2.0, 0.0, 1.0]])
        self.assertIsInstance(pm, starlink.Ast.Object)
        self.assertIsInstance(pm, starlink.Ast.Mapping)
        self.assertIsInstance(pm, starlink.Ast.PolyMap)
        self.assertTrue(pm.isaobject())
        self.assertTrue(pm.isamapping())
        self.assertTrue(pm.isapolymap())
        self.assertEqual(pm.Nin, 2)
        self.assertEqual(pm.Nout, 2)
        pin = np.array([[1.0, 2.0, 3], [0.0, 1.0, 2]])
        pout = pm.tran(pin, True)
        for xi, yi, xo, yo in zip(pin[0], pin[1], pout[0], pout[1], strict=True):
            xn = 1.2 * xi * xi - 0.5 * yi * xi
            yn = yi
            self.assertAlmostEqual(xn, xo)
            self.assertAlmostEqual(yn, yo)

        pm = starlink.Ast.PolyMap(None, [[1.2, 1.0, 2.0, 0.0], [-0.5, 1.0, 1.0, 1.0], [1.0, 2.0, 0.0, 1.0]])
        self.assertEqual(pm.Nin, 2)
        self.assertEqual(pm.Nout, 2)
        pout = pm.tran(pin, False)
        for xi, yi, xo, yo in zip(pin[0], pin[1], pout[0], pout[1], strict=True):
            xn = 1.2 * xi * xi - 0.5 * yi * xi
            yn = yi
            self.assertAlmostEqual(xn, xo)
            self.assertAlmostEqual(yn, yo)

        pm = starlink.Ast.PolyMap(
            [[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0], [1.0, 2.0, 1.0, 0.0], [-1.0, 2.0, 0.0, 1.0]],
            [[0.5, 1.0, 1.0, 0.0], [0.5, 1.0, 0.0, 1.0], [0.5, 2.0, 1.0, 0.0], [-0.5, 2.0, 0.0, 1.0]],
        )

        self.assertEqual(pm.Nin, 2)
        self.assertEqual(pm.Nout, 2)
        pout = pm.tran(pin, True)
        pnew = pm.tran(pout, False)

        for xi, yi, xn, yn in zip(pin[0], pin[1], pnew[0], pnew[1], strict=True):
            self.assertAlmostEqual(xn, xi)
            self.assertAlmostEqual(yn, yi)

        self.assertEqual(pm.NiterInverse, 4)
        self.assertEqual(pm.TolInverse, 1.0e-6)

        new = pm.polytran(False, 1.0e-8, 0.01, 2, [-1.0, -1.0], [1.0, 1.0])
        pout = new.tran(pin, True)
        pnew = new.tran(pout, False)
        for xi, yi, xn, yn in zip(pin[0], pin[1], pnew[0], pnew[1], strict=True):
            self.assertAlmostEqual(xn, xi)
            self.assertAlmostEqual(yn, yi)

    def test_MathMap(self):
        with self.assertRaises(TypeError):
            mathmap = starlink.Ast.MathMap(2, 1, "r = sqrt( x * x + y * y )", (1.0, "y=r/sqrt(2)"))

        with self.assertRaises(TypeError):
            mathmap = starlink.Ast.MathMap(2, 1, 1, ("x = r/sqrt(2)", "y=r/sqrt(2)"))

        mathmap = starlink.Ast.MathMap(2, 1, "r = sqrt( x * x + y * y )", ("x = r", "y=r"))
        self.assertEqual(mathmap.Class, "MathMap")
        self.assertIsInstance(mathmap, starlink.Ast.MathMap)
        self.assertEqual(mathmap.Nin, 2)
        self.assertEqual(mathmap.Nout, 1)

        pin = np.array([[1.0, 2.0, 3], [0.0, 1.0, 2]])
        pout = mathmap.tran(pin, True)
        for x, y, r in zip(pin[0], pin[1], pout[0], strict=True):
            rn = math.sqrt(x * x + y * y)
            self.assertAlmostEqual(rn, r)

        pin2 = mathmap.tran(pout, False)
        for r, x, y in zip(pout[0], pin2[0], pin2[1], strict=True):
            self.assertAlmostEqual(x, r)
            self.assertAlmostEqual(y, r)

    def test_Polygon(self):
        polygon = starlink.Ast.Polygon(starlink.Ast.Frame(2), [[0, 1, 0], [0, 1, 2]])
        self.assertIsInstance(polygon, starlink.Ast.Polygon)
        self.assertIsInstance(polygon, starlink.Ast.Region)
        self.assertIsInstance(polygon, starlink.Ast.Frame)
        self.assertIsInstance(polygon.getregionframe(), starlink.Ast.Frame)
        self.assertTrue(np.array_equal(polygon.getregionpoints(), [[0, 1, 0], [0, 1, 2]]))

        self.assertEqual(polygon.MeshSize, 200)
        polygon.MeshSize = 5
        self.assertEqual(polygon.MeshSize, 5)
        self.assertTrue(
            np.allclose(
                polygon.getregionmesh(),
                [
                    [0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0],
                    [0.0, 0.5, 1.0, 1.5, 2.0, 1.333333333333, 0.666666666667],
                ],
            ),
        )
        polygon.clear("MeshSize")
        self.assertEqual(polygon.MeshSize, 200)

        overlap = polygon.overlap(polygon)
        self.assertEqual(overlap, 5)
        testpolygon = starlink.Ast.Polygon(starlink.Ast.Frame(2), [[0, 1, 0], [1, 2, 3]])
        overlap = polygon.overlap(testpolygon)
        self.assertEqual(overlap, 4)
        array = np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]])
        new = starlink.Ast.outline(1, starlink.Ast.EQ, array, [-1, 2], [2, 5], 0.0, 4, [0, 3], True)
        pin = np.array([[0.0, 0.0, 0], [1.9, 2.1, 4.5]])
        pout = new.tran(pin, True)
        self.assertEqual(pout[0][0], starlink.Ast.BAD)
        self.assertEqual(pout[0][1], 0.0)
        self.assertEqual(pout[0][2], starlink.Ast.BAD)
        self.assertEqual(pout[1][0], starlink.Ast.BAD)
        self.assertAlmostEqual(pout[1][1], 2.1)
        self.assertEqual(pout[1][2], starlink.Ast.BAD)

        new2 = new.downsize(0, 3)
        self.assertTrue(new2.isapolygon())

        new = starlink.Ast.convex(1, starlink.Ast.EQ, array, [-1, 2], [2, 5], True)

        pin = np.array([[0.0, 0.0, 0.0, 0.0], [2.4, 2.6, 3.4, 3.7]])
        pout = new.tran(pin, True)
        self.assertEqual(pout[0][0], starlink.Ast.BAD)
        self.assertEqual(pout[0][1], 0.0)
        self.assertEqual(pout[0][2], 0.0)
        self.assertEqual(pout[0][3], starlink.Ast.BAD)
        self.assertEqual(pout[1][0], starlink.Ast.BAD)
        self.assertEqual(pout[1][1], 2.6)
        self.assertEqual(pout[1][2], 3.4)
        self.assertEqual(pout[1][3], starlink.Ast.BAD)

    def test_PointList(self):
        pointlist = starlink.Ast.PointList(starlink.Ast.Frame(2), [[0, 1, 0], [0, 1, 2]])
        self.assertIsInstance(pointlist, starlink.Ast.PointList)
        self.assertIsInstance(pointlist, starlink.Ast.Region)
        self.assertIsInstance(pointlist, starlink.Ast.Frame)
        self.assertIsInstance(pointlist.getregionframe(), starlink.Ast.Frame)
        overlap = pointlist.overlap(pointlist)
        self.assertEqual(overlap, 5)
        self.assertEqual(pointlist.ListSize, 3)

    def test_Table(self):
        table = starlink.Ast.Table()
        self.assertIsInstance(table, starlink.Ast.Table)
        self.assertIsInstance(table, starlink.Ast.KeyMap)
        with self.assertRaises(starlink.Ast.BADKEY):
            table["Fred"] = 123
        dims = [5, 2]
        table.addcolumn("Fred", starlink.Ast.DOUBLETYPE, dims)
        self.assertEqual(table.Ncolumn, 1)
        self.assertEqual(table.columnname(1), "FRED")
        self.assertEqual(int(table.get("ColumnType(Fred)")), starlink.Ast.DOUBLETYPE)
        dims = table.columnshape("Fred")
        self.assertEqual(dims[0], 5)
        self.assertEqual(dims[1], 2)
        self.assertEqual(table.get("ColumnUnit(Fred)"), "")
        with self.assertRaises(starlink.Ast.BADTYP):
            table["Fred(2)"] = 123
        with self.assertRaises(starlink.Ast.BADTYP):
            table["Fred(2)"] = 123.0
        table["Fred(2)"] = np.linspace(1, 10, 10)
        self.assertEqual(table.columnlength("Fred"), 10)
        self.assertEqual(table.columnndim("Fred"), 2)
        self.assertEqual(table.columnunit("Fred"), "")

    def test_FitsTable(self):
        table = starlink.Ast.FitsTable()
        self.assertIsInstance(table, starlink.Ast.FitsTable)
        self.assertIsInstance(table, starlink.Ast.Table)
        self.assertIsInstance(table, starlink.Ast.KeyMap)
        fc = starlink.Ast.FitsChan()
        fc.puttable(table, "Fred")
        tables = fc.gettables()
        self.assertEqual(len(tables), 1)
        keys = tables.keys()
        self.assertEqual(keys[0], "Fred")

    def test_Moc(self):
        moc = starlink.Ast.Moc("maxorder=18")
        self.assertIsInstance(moc, starlink.Ast.Moc)
        self.assertIsInstance(moc, starlink.Ast.Region)
        self.assertEqual(moc.MaxOrder, 18)
        moc.MinOrder = 11
        self.assertEqual(moc.MinOrder, 11)

        reg1 = starlink.Ast.Circle(starlink.Ast.SkyFrame(), 1, [1, 1], 2.0e-4)
        moc.addregion(reg1)
        self.assertAlmostEqual(moc.MocArea, 1.485, delta=1.0e-3)

        data = moc.getmocdata()
        self.assertEqual(len(data.shape), 1)
        self.assertEqual(data.shape[0], 385)
        self.assertEqual(data.dtype, np.int64)
        moc2 = starlink.Ast.Moc("maxorder=18")
        moc2.addmocdata(data)
        self.assertEqual(moc.overlap(moc2), 5)

        moc = starlink.Ast.Moc("maxorder=8,minorder=4")
        centre = [3.1415927, 0.75]
        sf = starlink.Ast.SkyFrame()
        reg1 = starlink.Ast.Circle(sf, 1, centre, 0.5)
        moc.addregion(reg1)
        self.assertAlmostEqual(moc.MaxRes, 824.5167, delta=1.0e-4)
        lbnd, ubnd = moc.getregionbounds()
        self.assertAlmostEqual(lbnd[0], 2.4235144, delta=1e-6)
        self.assertAlmostEqual(ubnd[0], 3.8596708, delta=1e-6)
        self.assertAlmostEqual(lbnd[1], 0.2499916, delta=1e-6)
        self.assertAlmostEqual(ubnd[1], 1.2504847, delta=1e-6)

        mesh = moc.getregionmesh(1)
        self.assertEqual(len(mesh.shape), 2)
        self.assertEqual(mesh.shape[0], 2)
        self.assertEqual(mesh.shape[1], 868)
        mxerr = math.radians(0.7 * 824.5167 / 3600.0)
        for i in range(868):
            point = [mesh[0][i], mesh[1][i]]
            self.assertAlmostEqual(sf.distance(centre, point), 0.5, delta=mxerr)
        self.assertEqual(moc.MocType, 4)
        self.assertEqual(moc.MocLength, 832)

        fc = moc.getmocheader()
        self.assertEqual(fc["NAXIS1"], 4)
        self.assertEqual(fc["NAXIS2"], 832)
        self.assertEqual(fc["TFORM1"], "1J")
        self.assertEqual(fc["MOCORDER"], 8)

        image = np.empty([100, 100], order="F")
        for j in range(100):
            dy = j + 1 - 50.5
            dy2 = dy * dy
            for i in range(100):
                dx = i + 1 - 50.5
                image[j][i] = math.sqrt(dx * dx + dy2)

        fc.emptyfits()
        fc["CRVAL1"] = 35.0
        fc["CRVAL2"] = 55.0
        fc["CRPIX1"] = 50.5
        fc["CRPIX2"] = 50.5
        fc["CDELT1"] = -0.01
        fc["CDELT2"] = 0.01
        fc["CTYPE1"] = "RA---TAN"
        fc["CTYPE2"] = "DEC--TAN"
        fc["CRVAL3"] = -22.9
        fc["CRPIX3"] = 1.0
        fc["CDELT3"] = 1.27
        fc["CTYPE3"] = "VRAD    "
        fc["CUNIT3"] = "km/s    "
        wcs = fc.read()

        moc = starlink.Ast.Moc()
        moc.addpixelmask(image, starlink.Ast.LT, 10, 0.0, wcs, 0)
        self.assertAlmostEqual(moc.MaxRes, 12.883, delta=1.0e-3)

        mesh = moc.getregionmesh(1)
        self.assertEqual(mesh.shape[1], 294)

        centre = [math.radians(35), math.radians(55)]
        mxerr = math.radians(0.01)
        for i in range(mesh.shape[1]):
            point = [mesh[0][i], mesh[1][i]]
            self.assertAlmostEqual(sf.distance(centre, point), 1.745e-3, delta=mxerr)

        centre = [0.0, 1.57]
        reg1 = starlink.Ast.Circle(sf, 1, centre, 0.3)
        moc = starlink.Ast.Moc("maxorder=8,minorder=4")
        moc.addregion(reg1)

        moc2 = starlink.Ast.Moc()
        moc2.addregion(moc)
        self.assertEqual(moc.overlap(moc2), 5)

        reg2 = starlink.Ast.Circle(sf, 1, centre, 0.2)
        reg2.negate()
        moc2 = starlink.Ast.Moc("maxorder=9,minorder=4")
        moc2.addregion(reg2)

        moc.addregion(moc2, starlink.Ast.AND)
        self.assertAlmostEqual(moc.MocArea, 1.843466e6, delta=1.0)

        moc2 = starlink.Ast.Moc("maxorder=7,minorder=4")
        moc2.addregion(reg2)

        moc.addregion(moc2, starlink.Ast.AND)
        self.assertAlmostEqual(moc.MocArea, 1.803054e6, delta=1.0)

        moc3 = starlink.Ast.Moc()
        moc3.MaxOrder = moc.MaxOrder
        for i in range(moc.MocLength):
            (order, npix) = moc.getcell(i)
            self.assertTrue(moc.testcell(order, npix, False))
            moc3.addcell(order, npix)

        self.assertEqual(moc.overlap(moc3), 5)
        self.assertFalse(moc.testcell(8, 123456, False))

        moc4 = starlink.Ast.Moc()
        json = moc4.addmocstring("1/1-2,4 2/12-14,21,23,25 8/")
        self.assertFalse(json)
        self.assertEqual(moc4.getmocstring(True), '{"1":[1,2,4],"2":[12,13,14,21,23,25],"8":[]}')

    def test_MocChan(self):
        ss = TextStream()
        ch = starlink.Ast.MocChan(ss, ss, "ReportLevel=3")
        self.assertIsInstance(ch, starlink.Ast.Object)
        self.assertIsInstance(ch, starlink.Ast.Channel)
        self.assertIsInstance(ch, starlink.Ast.MocChan)
        self.assertTrue(ch.isamocchan())
        self.assertTrue(ch.isachannel())
        self.assertTrue(ch.isaobject())

        a = "6/500 7/997,1000-1002 9/"
        ss.astsink(a)
        obj = ch.read()
        self.assertIsInstance(obj, starlink.Ast.Moc)
        self.assertEqual(obj.Class, "Moc")

        ss.reset()
        n = ch.write(obj)
        self.assertEqual(n, 1)

        # The cells of an order may be separated by commas when read, but
        # are always separated by spaces when written.
        b = ss.get()
        self.assertEqual(b[0], "6/500 7/997 1000-1002 9/")

    def test_ChebyMap(self):
        lbnd = [0.0, 0.0]
        ubnd = [10.0, 10.0]
        pm = starlink.Ast.ChebyMap(
            [
                [1.0, 1.0, 0.0, 0.0],
                [-2.0, 1.0, 1.0, 2.0],
                [1.0, 1.0, 0.0, 1.0],
                [1.5, 2.0, 0.0, 0.0],
                [-2.5, 2.0, 1.0, 2.0],
            ],
            lbnd,
            ubnd,
        )
        self.assertIsInstance(pm, starlink.Ast.Object)
        self.assertIsInstance(pm, starlink.Ast.Mapping)
        self.assertIsInstance(pm, starlink.Ast.PolyMap)
        self.assertIsInstance(pm, starlink.Ast.ChebyMap)
        self.assertTrue(pm.isaobject())
        self.assertTrue(pm.isamapping())
        self.assertTrue(pm.isapolymap())
        self.assertTrue(pm.isachebymap())
        self.assertEqual(pm.Nin, 2)
        self.assertEqual(pm.Nout, 2)

        pin = np.array([[0.0, 2.0, 6.0, 10.0], [2.0, 5.0, 8.0, 0.0]])
        pout = pm.tran(pin, True)
        for xin, yin, xo, yo in zip(pin[0], pin[1], pout[0], pout[1], strict=True):
            xi = 2.0 * (xin - lbnd[0]) / (ubnd[0] - lbnd[0]) - 1.0
            yi = 2.0 * (yin - lbnd[1]) / (ubnd[1] - lbnd[1]) - 1.0
            xv = 1 - 2 * xi * (2 * yi * yi - 1) + yi
            yv = 1.5 - 2.5 * xi * (2 * yi * yi - 1)
            self.assertAlmostEqual(xv, xo)
            self.assertAlmostEqual(yv, yo)

    def test_SplineMap(self) -> None:
        """Ensure that SplineMap is functioning correctly."""
        nx = 150  # Parameters matching the test in astshim.
        ny = 100
        k = 4
        a = 4.0
        b = 0.2
        c = 3.0
        xs = np.linspace(1, nx, nx)
        ys = np.linspace(1, ny, ny)

        fcx = np.zeros((nx, ny))
        fcy = np.zeros((nx, ny))
        for j in range(ny):
            y = ys[j]
            for i in range(nx):
                x = xs[i]
                fcx[i][j] = x + a * np.sin(b * x) * np.cos(b * y)
                fcy[i][j] = y + c * np.cos(b * x) * np.sin(b * y)

        try:
            from scipy.interpolate import RectBivariateSpline
        except ImportError:
            raise self.skipTest("Scipy required for SplineMap test") from None

        splinex = RectBivariateSpline(xs, ys, fcx, s=0)
        (tx, ty) = splinex.get_knots()
        arx = splinex.get_coeffs()

        spliney = RectBivariateSpline(xs, ys, fcy, s=0)
        ary = spliney.get_coeffs()

        splineMap = starlink.Ast.SplineMap(k, k, nx, ny, tx, ty, arx, ary)

        # Test forward and inverse transforms and compare with scipy.
        xval = np.array([0.0, 12.5, 12.0, 1.0, 15.0, 1.0, 95.0, 149.5, 151.2, 77.77])
        yval = np.array([-1.0, 8.8, 8.0, 1.0, 15.0, 76.0, 100.0, 99.8, 82.3, 54.3])

        u = splinex.ev(xval, yval)
        v = spliney.ev(xval, yval)

        outData = splineMap.tran(np.array([xval, yval]), True)

        outOfBounds = (xval > xs.max()) | (xval < xs.min()) | (yval < ys.min()) | (yval > ys.max())

        npt.assert_equal(outData[:, outOfBounds], starlink.Ast.BAD)
        npt.assert_almost_equal(outData[0, ~outOfBounds], u[~outOfBounds])
        npt.assert_almost_equal(outData[1, ~outOfBounds], v[~outOfBounds])

        reverseTrip = splineMap.tran(outData[:, ~outOfBounds].copy(), False)

        npt.assert_almost_equal(reverseTrip[0], xval[~outOfBounds])
        npt.assert_almost_equal(reverseTrip[1], yval[~outOfBounds])

        # Check that SplineMap attributes can be accessed and return expected
        # values.
        self.assertEqual(splineMap.InvTol, 1e-6)
        self.assertEqual(splineMap.InvNiter, 6)
        self.assertEqual(splineMap.OutUnit, False)

        # Check that they can be overridden after the fact.
        splineMap.InvNiter = 3
        self.assertEqual(splineMap.InvNiter, 3)

        # Initialize SplineMap with other attributes and check they are set
        # correctly.
        options = "InvNiter=5,InvTol=1e-7,OutUnit=1"
        splineMap = starlink.Ast.SplineMap(
            k,
            k,
            nx,
            ny,
            tx,
            ty,
            arx,
            ary,
            options=options,
        )
        self.assertEqual(splineMap.InvTol, 1e-7)
        self.assertEqual(splineMap.InvNiter, 5)
        self.assertEqual(splineMap.OutUnit, 1)


if __name__ == "__main__":
    #    starlink.Ast.watchmemory(10914)
    # unittest.main()
    print(f"Testing pyast version {starlink.Ast.__version__}\n")
    suite = unittest.TestLoader().loadTestsFromTestCase(TestAst)
    unittest.TextTestRunner(verbosity=2).run(suite)
    starlink.Ast.activememory("AST memory block still active")
