# Curve5 / Comparer — how the Bézier renderer works

A summary of the renderer's current design, the decisions behind it, and the open issues.
It was put together from Claude's working notes (last updated 2026-11-16), **not** from a fresh read of the code.
Several recent changes are marked "not yet built/timed", so the files in `Comparer/` are the ground truth.
Shader file names were renamed on `main` (e.g. `curve_vs.hlsl` → `CurveVert`, `CurveCommon.hlsli`), so some names below may be the old spellings.

---

## 1. Overview

D3D11 + HLSL. One app (`app.cpp`) holds several renderers side by side, each with its own copy of the same scene. That way you can compare them visually and in the Timings window:

| Renderer | Class | Draws | Primitive |
|---|---|---|---|
| Patterned | `BezierRenderer` (`bezier.*`) | dashes / dots / solid via `dash_length` + `spacing` | triangle strip per segment, SDF in PS |
| Solid | `BezierSolidRenderer` (`bezier_solid.*`) | solid stroke only, skips the pattern pipeline | triangle strip per segment (a 3-vertex covering-triangle variant also exists) |
| Dots | `BezierDotRenderer` (`bezier_dots.*`) | dots only (`spacing <= 0` → nothing) | one instanced screen-aligned quad per dot |
| Line | `BezierLineRenderer` (`bezier_line.*`) | 1 px colour-only reference | native `LINELIST`, no GS |

Curves can't move between renderers, so switching means building the scene again. A planned `CurveSwitcher` would own solid, dotted and patterned and route each curve by a simple rule: `dash_length == 0` → dotted, `spacing == 0` → solid, otherwise patterned.

Per-frame pipeline (patterned is the full version; the others are subsets):

```
CPU setters ──► dirty bits ──► split per-curve uploads (control points / colours / styles / indices)
                                   │
 compute:  calc_points ──► segmented scan (world + screen arc) ──► pattern_ini (count) ──► pattern_calc (place)
                                   │
 draw:     vertex shader (segment frame, joins, clipping) ──► pixel shader (SDF: shape → pattern coords → pattern)
```

---

## 2. Shared base — `BezierRendererBase` (`bezier_common.*`)

All four renderers derive from it directly. The old `BezierSplitRendererBase` was merged into it.

### Per-curve storage (already in GPU form, converted in the setters)
Parallel vectors: `cubic_points`, `color_data`, `style_words`, `spacings`, `dash_lengths`, `resolutions`, `merged`, `owners`. `TotalCurves()` gives the count.

- **Control points:** every curve is cubic. Linear and quadratic inputs are raised on the way in. Each curve is stored as one `row_major float3x4` (48 B): the rows are x/y/z and the columns are P0..P3. It is evaluated in Bernstein form as `mul(c.P, BernsteinWeights(t))`. Monomial K0..K3 and native-degree storage were both tried and dropped. Native degree roughly halved solid draw performance.
- **Colour:** C0/C1 are RGBA (`XMFLOAT4`) packed to 8 bits per channel, plus a min/max height band. If `min_height < max_height`, world Y inside the band drives the C0→C1 blend; otherwise the curve parameter t does.
- **Style word:** `halfWidth << 24 | front << 16 | back << 8 | join`. The width setter takes the **full** width and stores the half width in 0.25 px steps (0..63.75). In the shader, `HalfWidth = byte * 0.25`. Dots mask out the join byte. In the fixed-16 layout, bits `0x80`/`0x40` of the join byte mark merged neighbours and are masked off before the PS.
- **Pattern:** `dash_length` is the full length of one dash in **pixels**, cap to cap. `spacing` is the **world** arc length between dash centres. `spacing <= 0` is the only "solid" there is. A dot is just `dash_length = 0` with round caps, so the two round caps collapse into a disc of radius `halfWidth`.
- **Caps:** `cap_front` sits at the P0 end and `cap_back` at the far end. Both default to Butt.

### Dirty tracking and upload
- `CurveDirtyBits`: `DirtyPositions`, `DirtyColors`, `DirtyStyles`, `DirtyLayout`, `DirtyAll`. `BezierCurve::touch(parts)` sets `need_upload` and ORs the bits. Changing resolution or merge state calls `touch_layout()`.
- Each buffer is rewritten whole with `WRITE_DISCARD`. The split is per buffer, not per curve: a colour-only change uploads only the colour buffer.
- Buffers are over-allocated to `next_pow2` and shrink when usage falls to ¼. Live counts travel in the camera cbuffer (`TotalPointCount`, `TotalCurveCount`). **Always take counts from there, never from `GetDimensions()`.**
- Gotcha: `RWStructuredBuffer::Upload` uses `UpdateSubresource` with a null box, so it reads the full ByteWidth. CPU uploads into an over-allocated RW buffer must pass a vector sized to the whole allocation.
- Curves can be removed. `BezierCurve` handles are move-only and owning, and the destructor removes the curve.

### Merged curves (chains)
- `merge_with_previous` is a per-curve property. Merged curves are assumed to share their joint control point (P3 of curve k equals P0 of k+1).
- Every curve owns its full `resolution` samples. Merged curves are not one sample shorter.
- A per-segment map drives the solid, patterned and line draws: one instance or line per **real** segment. So there are no bridge segments, and the vertex shaders don't check `CurveBegins` for bridges.
- **Current experiment (2026-11-16):** solid and patterned use a fixed 16-sample layout per curve (`FixedResolution()` / `LayoutResolution(i)`). Shaders derive the curve and t from the instance or thread id with no lookups. Draws are `curves * 15` instances.
- `CatmullRomSpline` (`catmull_rom.*`) owns a chain of cubic links. End handling is Phantom (N+2 knots) or Mirror (N knots). Alpha is 0 for uniform, 0.5 for centripetal, 1 for chordal. Its style setters mirror `BezierCurve`.

### Camera
Reversed-Z with an infinite far plane: `ReversedInfinitePerspectiveFovLH`, depth = zNear/z, depth test GREATER, cleared to 0, 32-bit depth buffer. The shaders' near plane is `w - z = 0`.

---

## 3. Arc length — segmented scan

- `calc_points` evaluates each sample and writes the per-segment **world** arc length and, for the patterned renderer, the **screen** arc length. Patterned stores both as one `float2` buffer. Dots stores a scalar `float`.
- `SegmentedScan<T>` does an exclusive segmented prefix sum over those values. A curve's first point therefore gets 0, and its last point gets the curve total. Segments are flagged by `curve_begins`, a plain `StructuredBuffer` bitfield read as an SRV.
- **Precision:** the scan uses compensated reduce-then-scan (`precise` TwoSum). It stores **hi+lo pairs**, and the consumers use them end to end: pattern position, `ScreenArcBegin`, and the pattern and dot passes.
- ⚠️ `curve_begins` is both the scan's segment flag and (historically) the vertex shader's segment-validity test. Changing the bit pattern changes geometry *and* arc length together. See `unified_arc` below.

---

## 4. Patterned renderer

1. **`pattern_ini`** (per curve): `count = floor(totalWorldArc / spacing) + 1` when both values are > 0, else 0. The counts are summed atomically into pattern ranges. The CPU computes an upper bound from the control polygon (`floor(polygon / spacing) + 1`, per curve), so buffers are sized with **no GPU→CPU readback**, and the draw is indirect.
2. **`pattern_calc`** (per centre): binary-searches the world-arc samples for the centre's world distance, then interpolates the **screen** arc there. The output is the centre's screen-space position along the curve. The chain's last centre is marked with the sign bit, so the PS knows the upper bound without a separate chain buffer.
3. **Vertex shader:** builds a screen-space frame per segment B→C from the *projected* endpoints, with neighbours A (i−1) and D (i+2) for joins. It handles near-plane clipping and ships the interpolants:
   - `SDF.x` = signed lateral distance in px, `SDF.y` = segment-local arc (0 at B, `l_CB` at C), `SDF.z` = half-width, `SDF.w` = `l_CB`
   - `ScreenArcBegin` and the arc shear `ArcShear = tan(θ/2)` at each end
   - The strip extends one half-width past a terminus so caps have room.
4. **Pixel shader** works in three steps: (1) clip the stroke shape (body, cap and join SDFs), (2) convert to pattern coordinates, (3) apply the pattern SDF.
   - `patternArc = ScreenArcBegin + localArc + lateral * tan(θ/2)`. This **bisector arc shear** makes two segments agree on a pixel's arc at a joint, so dashes don't kink across seams.
   - SDF building blocks: `CurveBodySDF`, `CurveEndOvershoot`, `CurveRoundEndSDF`, `CurveCapSDF` (generic over a span), `CurveJoinSDF`, `CurveStrokeSDF`, `CurvePatternSDF`.
   - Identities: a Butt cap over a dash reduces to `|arc| − dash/2`, and a Round cap over a zero-length dash is a disc.
   - `CURVE_PATTERN_SHRINK_TO_FIT` (1) and `CURVE_PATTERN_FILL` (0.95) can be overridden in FxCompile.

---

## 5. Solid renderer

- Same frame, interpolants and SDFs as patterned, minus everything pattern-related. The shader code is **deliberately duplicated**, not shared through a common hlsli.
- **Terminus detection** uses per-segment neighbour flags from the VS instead of comparing the global screen arc.
- **5-vertex strip:** v0/v1 at B, v2/v3 at C, v4 is the join wedge. A turn of 90° or less gives a plain miter; sharper turns are bevelled by v4. An optimisation pass took the common path from 445 to 338 DXIL instructions, bit-identical. **Keep the `+0.5` in the NDC→screen map**: it makes coincident points round together into NaN, so the triangle is culled instead of drawing a broken join.
- **3-vertex covering-triangle variant:** `SDF.x/y` are affine functions of the pixel position, so any triangle containing the stroke gives identical PS inputs. The PS then has to cut joints itself along the angle bisector (a hard `discard`, not an AA blend). Against the exact capsule union it is pixel-exact for turns up to 150°. Its overdraw is about 1.7× median. Knobs: `SOLID_AA_MARGIN` (0.5), `SOLID_MITER_LIMIT` (1.0), `SOLID_TRIANGLE_PAD` (0.25).
- **Perf experiments:** precomputing sample positions in a compute pass (tried three times), fixed 64- and 32-sample pieces, and now the fixed 16-sample layout. 4000 curves at resolution 64 didn't improve much, and the bottleneck is still unidentified. Moving all curves off-screen halved the draw time, which points at the VS dependent-load chain.

---

## 6. Dots renderer

- `dot_calc_points` (2 points per thread) → scan (float) → `dot_ini` (same count as `pattern_ini`) → `dot_calc` (same binary search, but outputs `{SampleA, SampleB, t}`).
- `dot_vert` draws one instanced quad per dot (`DrawInstanced(4, dots)`, strip). It is screen-aligned and extends `halfWidth + DOT_QUAD_MARGIN` (1.5 px). The position is the lerp between the two projected samples. The **direction comes from the curve's projected derivative** at the dot's t, with the chord as a fallback. A dot behind the camera is dropped instead of clipped.
- `dot_ps`: `cap_front` shapes the half facing the curve start and `cap_back` the half facing the end. The split is decided from the tangent sign. This is exact and **deliberately differs** from `curve_ps`'s buggy front/back split (see below), so don't "unify" it.

---

## 7. Line renderer

A native `LINELIST`, `Draw(2 * segments)`. Each vertex evaluates its own sample with its owning curve, so joints are exact. Colour only, 1 px, no AA. It serves as the baseline for upload and evaluation cost.

---

## 8. App (`app.cpp`)

- Columns are drawn left to right in a fixed order, evenly spaced, and only the ticked ones appear. `BuildScene` runs once per renderer.
- Example scene groups: `wave` (one cubic), `petals[5]` (quadratics), `ribbon` (a Catmull-Rom chain diving through Z, the only merged group), `gallery[5]` (straight strokes showing each front/back cap combination). `APP_EXAMPLE_SCENE 0` turns the example scene off for perf tests.
- **Test tab:** a random curve spawner with a fixed-seed `mt19937`. There is one Add button per renderer, so you can load renderers unevenly, plus "Add to all three" for identical curves. It shows the sample-point count per renderer, which is what the buffers are actually sized by.
- **Pause really idles:** `scene_dirty` / `style_dirty` gate `PoseScene` / `ApplyStyle`. Camera orbiting still works because camera upload, the point pass and the pattern pass run every frame.

---

## 9. Known issues and open findings

1. **`clip()` never writes back the arc lengths.** In `curve_vs`, `distance_B`/`distance_C` are not `inout`. On a segment clipped by the frustum, `ScreenArcBegin` and world distance are the *unclipped* values, so dashes jump phase or vanish. A second-order issue: the screen component should be lerped with `s = t·C0.w / w(t)`, not `t`. Check whether this was fixed during the reversed-Z work.
2. **Near-plane poisoning:** an unguarded `xy /= w` in `calc_points` makes the screen-arc prefix sum NaN for the rest of the curve once a sample goes behind the eye.
3. **The pattern arc folds on short segments.** The shear unwinds `2·tan(θ/2)` over the ramp, and folding is safe only when `segLen > 4·hw·tan(θ/2)`. Any segment that triggers shrink-to-fit is guaranteed to fold. The real fix is to **subdivide joints sharper than ~60° once** (k=2 captures nearly all of the gain). After that, `CurveMaxArcShear = 8` stops mattering. Don't raise that clamp on its own.
4. **Wrong centre pair under perspective:** `i0 = floor(worldArc / spacing)` interpolated `noperspective` may not bracket the pixel. A cheap fix is to test `i0−1..i0+2`.
5. **Two cap problems in `curve_ps`:** interior dashes use `BackCap` at both ends, and the front/back split compares a world arc against a pixel offset.
6. **Depth write + test on AA fringe pixels** lets overlapping curves cut into each other, depending on draw order.
7. **Unifying arc length across a chain** by clearing `curve_begins` breaks four consumers. The correct approach is to give each curve a *window* of a chain-global pattern (`n0 = ceil(start/spacing)`, `n1 = floor(end/spacing)`).

## 10. Not yet built or timed (as of the notes)
Fixed 16-sample layout (solid + patterned), the third precomputed-positions try (replaced by the fixed layout), scan hi+lo end to end, reversed-Z, float3x4 control points, colour alpha / half-width packing.

---

## 11. Verification toolbox
- **dxc on Linux** (release tarball from GitHub) with `-HV 2016`, because HLSL 2021 rejects vector-conditional `?:`. Compile the whole tree before and after a change and diff the pass/fail lists. Use `-Fc` for instruction and load counts.
- **Python / C++ numeric ports** of the shaders, run old vs new over random scenes. Each check gets a deliberate-bug sentinel so the comparison can't pass blindly. Model HLSL NaN semantics for `min`/`max`.
- **C++ against stubbed Axodox / d3d11** with the real bezier headers, real DirectXMath and real imgui headers: `g++ -fsyntax-only`, or link and run under ASan/UBSan.

## 12. Code conventions
- Comments describe the code as it is now, never the change history. Leave a comment out when it isn't needed.
- Shader `.cso` names must be unique across folders, because FxCompile writes them flat.
- Files are CRLF.
