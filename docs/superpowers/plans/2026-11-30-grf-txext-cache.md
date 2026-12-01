# Cached Text Extents in the matplotlib Grf Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `grf_matplotlib.TxExt` an order of magnitude cheaper while returning the same tight, rotated text box it returns today.

**Architecture:** A shared helper turns an AST justification and up-vector into the shifted anchor, matplotlib alignment strings and rotation that `Text` already uses, so `Text` and `TxExt` cannot drift. `TxExt` measures each distinct (string, alignment, text properties, dpi) once at rotation zero as four pixel offsets from the anchor, caches them, and per call rotates the offsets about the anchor and maps them back to data coordinates. A new test module compares the result with the old add-draw-remove method.

**Tech Stack:** Python 3.11+, matplotlib (Agg backend in tests), numpy, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-11-30-grf-txext-cache-design.md`

## Global Constraints

- `requires-python = ">=3.11.0"`; no syntax or library newer than that.
- ruff configuration in `pyproject.toml`: `line-length = 110`, `target-version = "py311"`; `ruff check` and `ruff format --check` must pass on every changed Python file.
- matplotlib is an optional extra (`grf = ["matplotlib"]`), so the new test module must skip cleanly without it.
- `TxExt` returns eight floats: the four x coordinates then the four y coordinates of the corners, anti-clockwise from the text's own bottom-left; empty text returns eight zeros.
- `Text(text, x, y, just, upx, upy, boxprops=None)` keeps its signature and behaviour.
- The empirical correction (`self._xcorr`, `self._ycorr`, 0.15 of a character height) is applied to the anchor in both `Text` and `TxExt`.
- CI (`.github/workflows/build.yaml`) runs on Python 3.11 to 3.15t; a missing matplotlib wheel must not fail the job.
- Commit messages: imperative subject line, then the trailer lines `Generated with AI` and `Co-Authored-By: SLAC AI`.
- Development environment: `/tmp/pyastvenv` holds an editable install of this tree. Run tests with `/tmp/pyastvenv/bin/python -m pytest`.

## Review Focus

1. Inverted y axis (an image shown with the origin at the top): `TxExt` must still match what `Text` draws. Pinned in Task 2 by running the reference comparison on an axes with `set_ylim(200, 0)`.
2. Unequal axis scales (a 3000 by 200 image in an 8 by 6 inch figure): same requirement. Pinned in Task 2 with `xlim=(0, 3000)`.
3. Text size or font changed through `Attr` between calls: the cache must miss and the box must change. Pinned in Task 3.
4. Strings with leading or trailing spaces: the box must include them, as the grf contract requires. Pinned in Task 2 with the string `" 45 "`.
5. A zero-length up-vector: today `Text` applies no shift and no rotation and does not raise. Pinned in Task 2 by including `(0.0, 0.0)` in the up-vectors of the reference comparison.

---

### Task 1: Shared text layout helper

**Files:**
- Modify: `src/starlink/Grf.py` (`__init__` near line 150, before `self.Qch()`; `Text` at lines 359-397)
- Create: `src/starlink/ast/test/test_grf.py`

**Interfaces:**
- Produces: `grf_matplotlib._text_layout(self, x, y, just, upx, upy) -> tuple[float, float, str, str, float]` returning `(x, y, va, ha, rot)`: the anchor shifted by the empirical correction, the matplotlib `verticalalignment` and `horizontalalignment` strings, and the rotation in degrees (`math.atan2(-upx, upy) * Ast.DR2D`).
- Produces: `grf_matplotlib._extent_cache: dict`, created empty in `__init__` before `self.Qch()`.
- Produces: `Text` unchanged in signature and result; it now calls `_text_layout`.

- [ ] **Step 1: Write the test module with its helpers and the first test**

```python
"""Tests for the matplotlib implementation of the AST graphics interface."""

import unittest

import numpy.testing as npt
import pytest

import starlink.Ast as Ast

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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test_grf.py -v`
Expected: FAIL with `AttributeError: 'grf_matplotlib' object has no attribute '_text_layout'`

- [ ] **Step 3: Implement `_text_layout` and make `Text` use it**

Move the `just` to `va`/`ha` mapping, the rotation and the `_xcorr`/`_ycorr` shift out of `Text` into `_text_layout(self, x, y, just, upx, upy)`, placed just above `Text`. `Text` becomes: call `_text_layout`, copy `self.__props[Ast.grfTEXT]`, update it with `verticalalignment`, `horizontalalignment`, `rotation`, `rotation_mode="anchor"` and the optional `bbox`, build the `matplotlib.text.Text`, add it with `self.axes.add_artist`, return it. Add `self._extent_cache = {}` in `__init__` next to the `_xcorr`/`_ycorr` initialisation, before `self.Qch()`.

- [ ] **Step 4: Run the test and lint**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test_grf.py -v && ruff check src/starlink/Grf.py src/starlink/ast/test/test_grf.py && ruff format --check src/starlink/Grf.py src/starlink/ast/test/test_grf.py`
Expected: 1 passed; ruff reports no errors and no files to reformat.

- [ ] **Step 5: Commit**

```bash
git add src/starlink/Grf.py src/starlink/ast/test/test_grf.py
git commit -m "Factor the text layout rules out of grf_matplotlib.Text" -m "Generated with AI" -m "Co-Authored-By: SLAC AI"
```

---

### Task 2: Cached extent measurement and the new TxExt

**Files:**
- Modify: `src/starlink/Grf.py` (`TxExt` at lines 399-420; add `_text_offsets` above it)
- Test: `src/starlink/ast/test/test_grf.py`

**Interfaces:**
- Consumes: `_text_layout`, `_extent_cache` from Task 1.
- Produces: `grf_matplotlib._text_offsets(self, text, va, ha) -> numpy.ndarray` of shape (4, 2): display-coordinate offsets of the unrotated text box from its anchor, in the order bottom-left, bottom-right, top-right, top-left. Cached in `self._extent_cache` under `(text, va, ha, repr(sorted(props.items())), fig.dpi)` where `props` is `self.__props[Ast.grfTEXT]`.
- Produces: `TxExt(self, text, x, y, just, upx, upy) -> tuple[float, ...]` of length 8, as the Global Constraints state.

- [ ] **Step 1: Add the tests**

Add to `TestGrfMatplotlib`:

```python
    def test_extent_matches_reference(self):
        configs = [((0.0, 300.0), (0.0, 200.0)), ((0.0, 300.0), (200.0, 0.0)), ((0.0, 3000.0), (0.0, 200.0))]
        for xlim, ylim in configs:
            grf, fig, ax = make_grf(xlim, ylim)
            self.addCleanup(plt.close, fig)
            for fx, fy in ((0.5, 0.5), (0.1, 0.9)):
                x = xlim[0] + fx * (xlim[1] - xlim[0])
                y = ylim[0] + fy * (ylim[1] - ylim[0])
                for text in STRINGS:
                    for just in JUSTS:
                        for upx, upy in UPS:
                            with self.subTest(xlim=xlim, ylim=ylim, text=text, just=just, up=(upx, upy)):
                                got = grf.TxExt(text, x, y, just, upx, upy)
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
        # Text reading downwards: the baseline runs down the page and "up" points right.
        box = self.grf.TxExt("Label", 150.0, 100.0, "BL", 1.0, 0.0)
        xb, yb = box[:4], box[4:]
        self.assertLess(yb[1], yb[0])
        self.assertGreater(xb[2], xb[1])

    def test_rotated_box_is_tight(self):
        def sides(box):
            pts = self.ax.transData.transform(list(zip(box[:4], box[4:])))
            return (((pts[1] - pts[0]) ** 2).sum() ** 0.5, ((pts[2] - pts[1]) ** 2).sum() ** 0.5)

        flat = sides(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.0, 1.0))
        tilted = sides(self.grf.TxExt("Galactic longitude", 150.0, 100.0, "CC", 0.6, 0.8))
        npt.assert_allclose(tilted, flat, rtol=1e-6)

    def test_extent_is_measured_once_per_string(self):
        before = len(self.grf._extent_cache)
        self.grf.TxExt("270", 150.0, 100.0, "CC", 0.0, 1.0)
        self.grf.TxExt("270", 30.0, 180.0, "CC", 0.6, 0.8)
        self.assertEqual(len(self.grf._extent_cache), before + 1)
```

- [ ] **Step 2: Run the tests to verify the new behaviour is missing**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test_grf.py -v`
Expected: `test_empty_text_gives_zero_box` and `test_extent_is_measured_once_per_string` FAIL; `test_extent_matches_reference`, `test_corners_are_anticlockwise_from_bottom_left` and `test_rotated_box_is_tight` PASS against the old `TxExt` and are the regression guard for Step 3.

- [ ] **Step 3: Implement `_text_offsets` and rewrite `TxExt`**

Add `import numpy` to the module imports. The anchor-mode arithmetic is the algorithm, so:

```python
    def _text_offsets(self, text, va, ha):
        props = self.__props[Ast.grfTEXT]
        fig = self.axes.get_figure()
        key = (text, va, ha, repr(sorted(props.items())), fig.dpi)
        offsets = self._extent_cache.get(key)
        if offsets is None:
            tprops = props.copy()
            tprops.update(verticalalignment=va, horizontalalignment=ha, rotation=0.0, rotation_mode="anchor")
            otext = matplotlib.text.Text(0.0, 0.0, text, **tprops)
            otext.set_figure(fig)
            otext.set_transform(self.axes.transData)
            box = otext.get_window_extent(self.find_renderer(fig))
            anchor = self.axes.transData.transform((0.0, 0.0))
            corners = [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]]
            offsets = numpy.array(corners) - anchor
            self._extent_cache[key] = offsets
        return offsets

    def TxExt(self, text, x, y, just, upx, upy):
        if not text:
            return (0.0,) * 8
        x, y, va, ha, rot = self._text_layout(x, y, just, upx, upy)
        offsets = self._text_offsets(text, va, ha)
        angle = math.radians(rot)
        c, s = math.cos(angle), math.sin(angle)
        rotated = offsets @ numpy.array([[c, s], [-s, c]])
        tr = self.axes.transData
        corners = tr.inverted().transform(rotated + tr.transform((x, y)))
        return tuple(float(v) for v in corners[:, 0]) + tuple(float(v) for v in corners[:, 1])
```

Replace the comment above `TxExt` so it describes the cache and the rotation about the anchor; do not mention the previous implementation.

- [ ] **Step 4: Run the tests and lint**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test_grf.py -v && ruff check src/starlink/Grf.py src/starlink/ast/test/test_grf.py && ruff format --check src/starlink/Grf.py src/starlink/ast/test/test_grf.py`
Expected: 6 passed; ruff clean.

- [ ] **Step 5: Run the existing suite to confirm nothing else moved**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test.py -q`
Expected: all passed (the count printed is the baseline for the branch).

- [ ] **Step 6: Commit**

```bash
git add src/starlink/Grf.py src/starlink/ast/test/test_grf.py
git commit -m "Measure text extents once per string and rotate the cached box" -m "Generated with AI" -m "Co-Authored-By: SLAC AI"
```

---

### Task 3: Attribute changes reach the cache, and the speed check

**Files:**
- Test: `src/starlink/ast/test/test_grf.py`
- Probe (not committed): `/tmp/pyastprobe/probe.py`

**Interfaces:**
- Consumes: `TxExt`, `_text_offsets` from Task 2; `Attr(attr, value, prim)` as it exists.

- [ ] **Step 1: Add the tests**

```python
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
```

- [ ] **Step 2: Run the tests**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test_grf.py -v`
Expected: 8 passed. A failure here means the cache key omits a text property; fix the key in `_text_offsets`, not the test.

- [ ] **Step 3: Measure the gain on the fixture headers**

Run: `cd /tmp/pyastprobe && /tmp/pyastvenv/bin/python -I probe.py`
Expected: for `hpx` and `aitoff` the `TxExt` total is below 0.010 s (it was 0.085 to 0.089 s for 90 calls) and the `grid=` total drops by about 0.08 s. Record the numbers for the pull request description.

- [ ] **Step 4: Lint and commit**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && ruff check src/starlink/ast/test/test_grf.py && ruff format --check src/starlink/ast/test/test_grf.py`
Expected: clean.

```bash
git add src/starlink/ast/test/test_grf.py
git commit -m "Test that text attribute changes reach the extent cache" -m "Generated with AI" -m "Co-Authored-By: SLAC AI"
```

---

### Task 4: CI runs the Grf tests, and the release note

**Files:**
- Modify: `.github/workflows/build.yaml:47-49` (install step) and `:59-61` (test step)
- Modify: `README.md:20` (History section)

**Interfaces:**
- Consumes: `src/starlink/ast/test/test_grf.py` from Tasks 1 to 3, which skips itself when matplotlib is absent.

- [ ] **Step 1: Add a tolerant matplotlib install and run the new test file**

After the `Install pytest packages` step add:

```yaml
      - name: Install matplotlib for the Grf tests
        run: |
          uv pip install --system matplotlib || echo "matplotlib unavailable; the Grf tests will be skipped"
```

Change the `Run tests` command to:

```yaml
          pytest -r a -v src/starlink/ast/test/test.py src/starlink/ast/test/test_grf.py
```

- [ ] **Step 2: Check the workflow still parses**

Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && python -c "import yaml, sys; yaml.safe_load(open('.github/workflows/build.yaml')); print('ok')"`
Expected: `ok`

- [ ] **Step 3: Add the release note**

Insert directly under the `## History` heading in `README.md`:

```markdown
### Unreleased

* The matplotlib Grf backend measures each text string once and caches the result,
  so `Plot.grid` spends far less time in `TxExt` when a plot is redrawn while zooming.
```

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/build.yaml README.md
git commit -m "Run the Grf tests in CI and note the faster text extents" -m "Generated with AI" -m "Co-Authored-By: SLAC AI"
```

---

### Final verification

- [ ] Run: `cd /sdf/home/t/timj/WORK/starlink-pyast && /tmp/pyastvenv/bin/python -m pytest src/starlink/ast/test/test.py src/starlink/ast/test/test_grf.py -q && ruff check src/starlink/Grf.py src/starlink/ast/test/test_grf.py && ruff format --check src/starlink/Grf.py src/starlink/ast/test/test_grf.py && git status --short`
  Expected: all tests pass, ruff clean, and `git status` shows only the pre-existing untracked `lscratch/` directory.
