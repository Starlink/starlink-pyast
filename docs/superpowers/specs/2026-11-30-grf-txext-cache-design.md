# Fast, exact text extents in the matplotlib Grf backend

Date: 2026-11-30

## Intent

Interactive zooming of an AST grid in a Jupyter notebook re-runs `Plot.grid`
on every view change.
Timing the matplotlib Grf backend on fixture headers shows that the C library
takes 10 to 90 ms per grid while the Python callbacks take about 100 ms, of
which about 85 ms is `TxExt`.
Each `TxExt` call builds a `Text` artist with a bbox patch, adds it to the
axes, renders it, reads the patch corners, and removes it: about 0.85 ms per
call, 90 calls per grid.
The goal is to make `TxExt` an order of magnitude cheaper without changing the
boxes it returns.

## Goals

- `TxExt` returns the same tight, rotated box as today, to within floating
  point noise, for every justification and up-vector.
- A grid's `TxExt` cost drops from about 85 ms to under 10 ms.
- `Text` and `TxExt` keep agreeing on where a string lands, including the
  empirical 0.15 character-height shift applied in `Text`.

## Non-goals

- Changing what AST draws, or how many labels it keeps.
- Speeding up `Line` or `Text` (together under 20 ms per grid).
- Supporting backends that cannot supply a renderer.

## Anti-goals

- Reproducing matplotlib's text layout arithmetic by hand.
  That would drift from what `Text` draws.
- Returning the axis-aligned extent of rotated text.
  AST would see rotated labels as larger than they are and drop more of them.

## Constraints

- The grf contract wants four corners, anti-clockwise, starting at the text's
  own bottom-left, including leading and trailing spaces.
- `Attr` can change the text size, font and colour between calls, so a cache
  must key on the current text properties.
- The renderer is found lazily by `find_renderer`; nothing may require a
  canvas draw per call.
- The code must stay ruff clean under the repository configuration.

## Approaches

1. Measure a detached `Text` with `get_window_extent`, no add or draw.
   Measured at 0.15 ms per call, but the result is the axis-aligned extent of
   the rotated text, not the tight box the current code returns.
   Rejected: changes what AST sees for rotated labels.
2. Compute corners from the renderer's width, height and descent.
   Fastest, but duplicates matplotlib's alignment rules (`T`, `C`, `B`, `M`
   mappings, multi-line layout) and would drift.
   Rejected.
3. Measure once at rotation zero, cache, rotate per call.
   For each distinct (string, justification, text properties, dpi), build the
   `Text` at rotation 0 through the same code path `Text` uses, take its
   window extent as four pixel offsets from the anchor, and cache them.
   Per call, transform the anchor to pixels, rotate the offsets about it by
   the up-vector angle, and invert to data coordinates.
   With `rotation_mode="anchor"` this is exactly matplotlib's own layout, so
   the box stays tight and exact, and zooming never invalidates the cache
   because pixel offsets do not depend on the data transform.
   **Chosen.**

## Design

- Factor the justification and up-vector handling out of `Text` into a helper
  that both `Text` and the extent path call, so the two cannot drift.
- Apply the empirical 0.15 character-height shift to the anchor in both paths.
- The cache maps (text, vertical alignment, horizontal alignment, frozen text
  properties, figure dpi) to four pixel offsets from the anchor, in the order
  bottom-left, bottom-right, top-right, top-left of the unrotated text.
- Per call: shift the anchor, transform it to display coordinates with the
  axes data transform, rotate the cached offsets by the angle of the
  up-vector, add them to the anchor, and transform back to data coordinates.
- `Qch` keeps calling `TxExt`; it benefits from the cache automatically.

## Tests

- A reference implementation of the old add-draw-remove method lives in the
  test module.
  For a set of strings, all nine justifications and several up-vectors, the
  new corners match the reference to a small tolerance.
- The corner order is checked against the reference, not just the set of
  corners.
- A change of text size through `Attr` changes the returned box.
- A timing check in the development probe (not in the test suite) confirms
  the gain on the fixture headers.

## Left to the builder

- Whether the helper returns matplotlib alignment strings or an enum.
- The exact tolerance of the comparison (floating point noise only).
- How the cache is bounded, if at all; a grid produces well under a thousand
  distinct keys.
