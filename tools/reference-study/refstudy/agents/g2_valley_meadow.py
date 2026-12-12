"""Group 2 measurements: valley light, trails, meadows, cliffs and flowers.

The annotations are deliberately data-driven.  Regions carry free-form
attributes; this module understands these roles:

- ``detail_patch``: octave-band RMS contrast spectra, grouped across ordinal
  depth by ``detail_series``.
- ``terrain_region`` plus ``cover_patch``: rasterized vegetation-class
  coverage fractions.  A cover patch names its parent with
  ``coverage_parent`` and its class with ``cover_class``.
- ``boundary_strip`` plus optional ``boundary_lane``: luminance/colour steps
  and image-plane transition widths.  Strips in one ``boundary_group`` are
  aggregated by ``boundary_side``.
- ``comparison_patch``: paired surface statistics aggregated by
  ``compare_group`` and ``compare_side`` (shaft/non-shaft, trail/meadow,
  flower/grass, snow/rock and similar pairs).
- ``sky_patch``: luminance summary and vertical image-row gradient.

All coordinates and widths remain image-plane pixel quantities.  Depth stays
ordinal; no physical distance, illumination, area or material constant is
inferred here.
"""

from collections import defaultdict
import os

import numpy as np

from ..api import measurement, prepare, unavailable
from ..stats import chroma_ratio, detail_at_scales, luminance_summary, vertical_gradient

DETAIL_SCALES = (2, 4, 8, 16, 32)


def _role(reg):
    return reg.get("attributes", {}).get("role", "")


def _regions(annotation, role):
    return [r for r in annotation["regions"] if _role(r) == role]


def _saturation_summary(img_u8, mask):
    """HSV-like saturation of display-encoded RGB pixels inside a mask.

    This is not a physical colourfulness measure.  It is a stable dimensionless
    description of how much channel separation the processed photograph carries.
    """
    rgb = img_u8[:, :, :3].astype(np.float64) / 255.0
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.zeros_like(mx)
    np.divide(mx - mn, np.maximum(mx, 1e-12), out=sat, where=mx > 1e-12)
    channel_sum = rgb.sum(axis=2)
    spread = np.zeros_like(mx)
    np.divide(mx - mn, np.maximum(channel_sum, 1e-12), out=spread, where=channel_sum > 1e-12)
    vals = sat[mask]
    sp = spread[mask]
    if vals.size == 0:
        raise ValueError("empty sample")
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "p90": float(np.percentile(vals, 90)),
        "channel_spread_mean": float(sp.mean()),
        "channel_spread_median": float(np.median(sp)),
        "channel_spread_p90": float(np.percentile(sp, 90)),
        "sample_count": int(vals.size),
    }


def _surface_stats(img_u8, lum, mask):
    """Luminance, linear-colour direction and display saturation for a mask."""
    ls = luminance_summary(lum, mask)
    cr = chroma_ratio(img_u8, mask)
    sat = _saturation_summary(img_u8, mask)
    lum_mean = max(ls["mean"], 1e-12)
    normalized_rgb = [float(c / lum_mean) for c in cr["mean_rgb"]]
    return {
        "luminance": ls,
        "mean_linear_rgb": [float(x) for x in cr["mean_rgb"]],
        "luminance_normalized_rgb": normalized_rgb,
        "blue_over_red": float(cr["blue_over_red"]),
        "green_over_red": float(cr["green_over_red"]),
        "saturation": sat,
    }


def _union_masks(masks, regs):
    out = None
    for reg in regs:
        m = masks[reg["id"]]
        out = m.copy() if out is None else (out | m)
    if out is None:
        raise ValueError("no regions to union")
    return out


def _detail_measurements(annotation, ctx, out):
    lum, masks = ctx["lum"], ctx["masks"]
    spectra = {}
    for reg in _regions(annotation, "detail_patch"):
        rid = reg["id"]
        mask = masks[rid]
        det = detail_at_scales(lum, mask, scales=DETAIL_SCALES)
        counts = {int(k): int(v) for k, v in det["sample_count_by_scale"].items()}
        finite_rms = {}
        finite_var = {}
        finite_counts = {}
        for s in DETAIL_SCALES:
            rms = det["rms_by_scale"][str(s)]
            if np.isfinite(rms) and counts.get(s, 0) > 0:
                finite_rms[str(s)] = float(rms)
                finite_var[str(s)] = float(det["variance_by_scale"][str(s)])
                finite_counts[str(s)] = int(counts[s])
        if not finite_rms:
            out.append(
                unavailable(
                    f"detail_spectrum_{rid}",
                    reg["question"],
                    "No octave band had a fully supported 2s window inside the annotated region.",
                    regions=[rid],
                    kind="detail_spectrum",
                )
            )
            continue
        ls = luminance_summary(lum, mask)
        rel_rms = {k: float(v / max(ls["mean"], 1e-12)) for k, v in finite_rms.items()}
        coarse = finite_rms.get("32")
        shape32 = {k: float(v / coarse) for k, v in finite_rms.items()} if coarse and coarse > 1e-12 else {}
        attrs = reg.get("attributes", {})
        sample_count = int(mask.sum())
        spectra[rid] = {
            "region": reg,
            "rms": finite_rms,
            "relative_rms": rel_rms,
            "shape32": shape32,
            "counts": finite_counts,
            "sample_count": sample_count,
            "mean_luminance": float(ls["mean"]),
        }
        out.append(
            measurement(
                f"detail_spectrum_{rid}",
                reg["question"],
                "detail_spectrum",
                [rid],
                "For each octave s, the detail image is boxmean_s(luminance)-boxmean_2s(luminance); the value is its RMS over anchors whose full 2s window lies inside the region. Relative RMS divides that RMS by the region mean luminance; the shape value divides each octave by the 32 px octave RMS inside the same region.",
                "relative luminance for RMS; dimensionless for mean-normalized and 32 px-normalized RMS; pixel anchors in counts",
                {
                    "surface": attrs.get("surface", reg["label"]),
                    "depth_order_ordinal": reg.get("depth_order"),
                    "rms_by_scale": finite_rms,
                    "variance_by_scale": finite_var,
                    "relative_rms_by_scale": rel_rms,
                    "shape_normalized_to_32px_rms": shape32,
                    "anchor_sample_count_by_scale": finite_counts,
                    "anchor_sample_count_summed_over_octaves": int(sum(finite_counts.values())),
                    "mean_luminance": float(ls["mean"]),
                },
                sample_count,
                0.9 * float(reg.get("confidence", 0.7)),
                assumptions=["the annotated polygon is one surface/depth stratum as labelled"],
                limitations=[
                    "the band-pass measure includes shading and cast-shadow structure as well as material texture",
                    "anchor counts overlap between windows and are not independent statistical samples",
                ],
            )
        )

    series = defaultdict(list)
    for rid, item in spectra.items():
        sname = item["region"].get("attributes", {}).get("detail_series")
        if sname and item["region"].get("depth_order") is not None:
            series[sname].append((rid, item))

    for sname, items in sorted(series.items()):
        if len({it["region"].get("depth_order") for _rid, it in items}) < 2:
            continue
        items = sorted(items, key=lambda x: (x[1]["region"].get("depth_order"), x[0]))
        entries = []
        for rid, it in items:
            entries.append(
                {
                    "region": rid,
                    "depth_order_ordinal": int(it["region"]["depth_order"]),
                    "surface": it["region"].get("attributes", {}).get("surface", it["region"]["label"]),
                    "rms_by_scale": it["rms"],
                    "relative_rms_by_scale": it["relative_rms"],
                    "shape_normalized_to_32px_rms": it["shape32"],
                    "anchor_sample_count_by_scale": it["counts"],
                    "region_pixel_count": it["sample_count"],
                    "mean_luminance": it["mean_luminance"],
                }
            )
        nearest_depth = min(e["depth_order_ordinal"] for e in entries)
        farthest_depth = max(e["depth_order_ordinal"] for e in entries)
        near_entries = [e for e in entries if e["depth_order_ordinal"] == nearest_depth]
        far_entries = [e for e in entries if e["depth_order_ordinal"] == farthest_depth]
        ratios = {}
        rel_ratios = {}
        shape_ratios = {}
        for s in DETAIL_SCALES:
            key = str(s)
            near_vals = [e["rms_by_scale"][key] for e in near_entries if key in e["rms_by_scale"]]
            far_vals = [e["rms_by_scale"][key] for e in far_entries if key in e["rms_by_scale"]]
            if near_vals and far_vals and float(np.mean(near_vals)) > 1e-12:
                ratios[key] = float(float(np.mean(far_vals)) / float(np.mean(near_vals)))
            near_rel = [e["relative_rms_by_scale"][key] for e in near_entries if key in e["relative_rms_by_scale"]]
            far_rel = [e["relative_rms_by_scale"][key] for e in far_entries if key in e["relative_rms_by_scale"]]
            if near_rel and far_rel and float(np.mean(near_rel)) > 1e-12:
                rel_ratios[key] = float(float(np.mean(far_rel)) / float(np.mean(near_rel)))
            near_shape = [e["shape_normalized_to_32px_rms"][key] for e in near_entries if key in e["shape_normalized_to_32px_rms"]]
            far_shape = [e["shape_normalized_to_32px_rms"][key] for e in far_entries if key in e["shape_normalized_to_32px_rms"]]
            if near_shape and far_shape and float(np.mean(near_shape)) > 1e-12:
                shape_ratios[key] = float(float(np.mean(far_shape)) / float(np.mean(near_shape)))
        regids = [rid for rid, _it in items]
        conf = min(float(it["region"].get("confidence", 0.7)) for _rid, it in items) * 0.8
        out.append(
            measurement(
                f"detail_persistence_{sname}",
                f"Does octave-band ground detail persist into progressively farther ordinal depth strata in the {sname} series?",
                "detail_persistence",
                regids,
                "Detail spectra from every patch in one labelled surface series are ordered by annotation depth_order. Farthest/nearest ratios are reported separately for each octave; equal-depth duplicate patches are averaged before the ratio. The shape ratio first normalizes each spectrum by its own 32 px RMS, separating the distribution of detail across scales from changes in overall contrast.",
                "dimensionless far-over-near ratio; component spectra in relative luminance",
                {
                    "series": entries,
                    "nearest_depth_order_ordinal": int(nearest_depth),
                    "farthest_depth_order_ordinal": int(farthest_depth),
                    "farthest_over_nearest_rms_ratio": ratios,
                    "farthest_over_nearest_relative_rms_ratio": rel_ratios,
                    "farthest_over_nearest_32px_normalized_shape_ratio": shape_ratios,
                },
                int(sum(it["sample_count"] for _rid, it in items)),
                conf,
                assumptions=["regions in one series are meaningfully comparable surface strata despite changing image position"],
                limitations=[
                    "atmospheric haze, focus, local illumination and surface albedo all contribute to the measured spectra",
                    "depth_order is ordinal only; no physical distance or magnification is inferred",
                ],
            )
        )


def _coverage_measurements(annotation, ctx, out):
    masks = ctx["masks"]
    covers = defaultdict(list)
    for reg in _regions(annotation, "cover_patch"):
        parent = reg.get("attributes", {}).get("coverage_parent")
        if parent:
            covers[parent].append(reg)

    for parent in _regions(annotation, "terrain_region"):
        pid = parent["id"]
        members = covers.get(pid, [])
        if not members:
            continue
        pmask = masks[pid]
        parent_count = int(pmask.sum())
        if parent_count <= 0:
            continue
        by_class = defaultdict(list)
        for reg in members:
            by_class[reg.get("attributes", {}).get("cover_class", reg["label"])].append(reg)
        fractions = {}
        pixel_counts = {}
        region_ids = {}
        union_any = np.zeros_like(pmask, dtype=bool)
        sum_class_pixels = 0
        for cls, regs in sorted(by_class.items()):
            u = _union_masks(masks, regs) & pmask
            n = int(u.sum())
            union_any |= u
            sum_class_pixels += n
            fractions[cls] = float(n / parent_count)
            pixel_counts[cls] = n
            region_ids[cls] = [r["id"] for r in regs]
        overlap_excess = int(sum_class_pixels - int(union_any.sum()))
        all_ids = [r["id"] for r in members]
        conf = min(float(r.get("confidence", 0.65)) for r in [parent] + members) * 0.85
        mode = parent.get("attributes", {}).get("coverage_mode", "annotated_visible_patches")
        limitations = [
            "fractions are image-region coverage, not physical ground area",
            "cover classes can overlap in nature; overlapping annotated masks are counted in every class they belong to",
        ]
        if mode == "dominant_cover_approximation":
            limitations.append("subclass polygons delineate areas dominated by each cover class; porous mixtures inside those polygons are still counted wholly toward the dominant class")
        elif mode != "exhaustive_approximation":
            limitations.append("subclass polygons mark visible contiguous patches; small scattered instances outside those patches are not represented")
        out.append(
            measurement(
                f"vegetation_coverage_{pid}",
                parent["question"],
                "coverage_fraction",
                [pid] + all_ids,
                "Each subclass mask is the union of its annotated cover polygons, intersected with the parent terrain mask using numpy boolean operations. Fractions are subclass intersection pixels divided by all parent-mask pixels.",
                "dimensionless fraction of parent terrain-region pixels; pixel counts",
                {
                    "coverage_mode": mode,
                    "parent_pixel_count": parent_count,
                    "fraction_by_cover_class": fractions,
                    "pixel_count_by_cover_class": pixel_counts,
                    "regions_by_cover_class": region_ids,
                    "union_of_subclasses_fraction": float(int(union_any.sum()) / parent_count),
                    "union_of_subclasses_pixel_count": int(union_any.sum()),
                    "unclassified_remainder_fraction": float((parent_count - int(union_any.sum())) / parent_count),
                    "overlap_excess_pixel_count": overlap_excess,
                },
                parent_count,
                conf,
                assumptions=["the parent polygon is one terrain stratum and subclass polygons represent the surface classes named in their labels"],
                limitations=limitations,
            )
        )


def _centroid(mask):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("empty mask")
    return np.array([float(xs.mean() + 0.5), float(ys.mean() + 0.5)], dtype=np.float64)


def _boundary_axis(mask_a, mask_b):
    """Estimate the across-boundary axis from the elongated strip geometry.

    Boundary strips are long thin regions parallel to the edge.  The first PCA
    axis of each strip is therefore a boundary-tangent estimate; the aligned
    elongation-weighted mean tangent's perpendicular is the local normal.  The
    normal is oriented so it points from side A toward side B.  If the strips
    are not elongated enough for PCA to be meaningful, the centroid separation
    is the fallback.  Returns (unit axis, projected
    centroid separation, Euclidean centroid separation).
    """
    ca = _centroid(mask_a)
    cb = _centroid(mask_b)
    separation = cb - ca
    euclidean = float(np.linalg.norm(separation))
    if euclidean <= 1e-12:
        raise ValueError("boundary strip centroids coincide")
    fallback = separation / euclidean
    tangents = []
    for mask in (mask_a, mask_b):
        ys, xs = np.nonzero(mask)
        if xs.size < 16:
            continue
        coords = np.stack([xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5], axis=1)
        centered = coords - coords.mean(axis=0)
        cov = (centered.T @ centered) / max(coords.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        elongation = float(eigvals[order[0]] / max(eigvals[order[-1]], 1e-12))
        if elongation >= 1.2:
            tangents.append((eigvecs[:, order[0]], elongation))
    if len(tangents) < 2:
        axis = fallback
    else:
        (ta, ea), (tb, eb) = tangents
        if float(ta @ tb) < 0.0:
            tb = -tb
        tangent = ta * ea + tb * eb
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        axis = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        axis /= max(np.linalg.norm(axis), 1e-12)
        if float(axis @ separation) < 0.0:
            axis = -axis
    projected = float(separation @ axis)
    if projected <= 1e-9:
        axis = fallback
        projected = float(separation @ axis)
    return axis, projected, euclidean


def _isotonic_weighted(y, w):
    """Weighted increasing isotonic fit by pool-adjacent-violators."""
    blocks = []
    for yy, ww in zip(y, w):
        if ww <= 0 or not np.isfinite(yy):
            continue
        blocks.append([float(yy) * float(ww), float(ww), 1])
        while len(blocks) >= 2 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][2] += b[2]
    vals = []
    reps = []
    for total, weight, count in blocks:
        vals.append(total / max(weight, 1e-12))
        reps.append(count)
    return np.concatenate([[v] * n for v, n in zip(vals, reps)])[: len(y)]


def _crossing_position(xs, ys, level):
    """First linearly interpolated crossing of level, allowing flat segments."""
    for i in range(1, len(xs)):
        y0, y1 = ys[i - 1], ys[i]
        if (y0 - level) * (y1 - level) > 0:
            continue
        if y0 == y1:
            if y0 == level:
                return float(xs[i])
            continue
        t = (level - y0) / (y1 - y0)
        if 0.0 <= t <= 1.0:
            return float(xs[i - 1] + t * (xs[i] - xs[i - 1]))
    return None


def _transition_profile(lum, lane_mask, mask_a, mask_b):
    """Project lane pixels across an annotated boundary and estimate 10-90% width.

    Returns (value_dict, reason).  Exactly one of the two is None.  The method
    uses the PCA tangent of the elongated strips to define a local boundary
    normal, bins lane pixels at approximately one image pixel perpendicular
    spacing, medians each bin, then applies a weighted monotone isotonic fit
    before finding the 10% and 90% crossings between the two strip-median
    endpoint levels.  Natural texture can otherwise
    produce spurious level crossings inside the nominally flat strips.
    """
    try:
        ca = _centroid(mask_a)
        cb = _centroid(mask_b)
        axis, projected_span, euclidean_span = _boundary_axis(mask_a, mask_b)
    except ValueError as e:
        return None, str(e)
    if projected_span < 3.0:
        return None, "boundary strip centroids project less than 3 px apart, so no across-boundary axis is defined"
    ys, xs = np.nonzero(lane_mask)
    n = int(xs.size)
    if n < 64:
        return None, f"boundary lane contains only {n} px"
    coords = np.stack([xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5], axis=1)
    t = (coords - ca) @ axis
    vals = lum[ys, xs]
    order = np.argsort(t)
    t, vals = t[order], vals[order]
    bin_width = 1.0
    bins = np.floor((t - t.min()) / bin_width).astype(int)
    bcenters = []
    bmed = []
    bweight = []
    for b in np.unique(bins):
        sel = bins == b
        if int(sel.sum()) < 3:
            continue
        bcenters.append(float(t[sel].mean()))
        bmed.append(float(np.median(vals[sel])))
        bweight.append(float(sel.sum()))
    if len(bcenters) < 8:
        return None, f"only {len(bcenters)} populated projection bins across the boundary lane"
    xarr = np.asarray(bcenters, dtype=np.float64)
    yarr = np.asarray(bmed, dtype=np.float64)
    warr = np.asarray(bweight, dtype=np.float64)
    la = float(np.median(lum[mask_a]))
    lb = float(np.median(lum[mask_b]))
    delta = lb - la
    if abs(delta) < 1e-9:
        return None, "the two boundary strips have indistinguishable mean luminance"
    increasing = delta > 0.0
    oriented = yarr if increasing else -yarr
    fit = _isotonic_weighted(oriented, warr)
    fitted = fit if increasing else -fit
    if len(fitted) != len(xarr):
        return None, "internal monotone profile length mismatch"
    level10 = la + 0.1 * delta
    level90 = la + 0.9 * delta
    x10 = _crossing_position(xarr, fitted, level10)
    x90 = _crossing_position(xarr, fitted, level90)
    if x10 is None or x90 is None:
        return None, "the monotone projected luminance profile never spans the annotated strip endpoints"
    width = float(x90 - x10)
    if not np.isfinite(width) or width <= 0.0:
        return None, "the monotone profile produced a non-positive transition width"
    return {
        "transition_width_px": width,
        "width_quantization_limit_px": 1.0,
        "projection_bin_count": int(len(xarr)),
        "projection_lane_pixel_count": n,
        "strip_centroid_projected_separation_px": float(projected_span),
        "strip_centroid_euclidean_separation_px": float(euclidean_span),
        "position_10_percent_px": float(x10),
        "position_90_percent_px": float(x90),
        "endpoint_median_relative_luminance": {"side_a": la, "side_b": lb},
    }, None


def _boundary_measurements(img_u8, annotation, ctx, out):
    lum, masks = ctx["lum"], ctx["masks"]
    strips = defaultdict(lambda: defaultdict(list))
    lanes = defaultdict(list)
    for reg in _regions(annotation, "boundary_strip"):
        attrs = reg.get("attributes", {})
        group = attrs.get("boundary_group")
        side = attrs.get("boundary_side")
        if group and side:
            strips[group][side].append(reg)
    for reg in _regions(annotation, "boundary_lane"):
        group = reg.get("attributes", {}).get("boundary_group")
        if group:
            lanes[group].append(reg)

    for group, side_map in sorted(strips.items()):
        if len(side_map) < 2:
            continue
        sides = sorted(side_map)
        side_a, side_b = sides[0], sides[1]
        regs_a, regs_b = side_map[side_a], side_map[side_b]
        mask_a = _union_masks(masks, regs_a)
        mask_b = _union_masks(masks, regs_b)
        lane_regs = lanes.get(group, [])
        lane_mask = (_union_masks(masks, lane_regs) if lane_regs else (mask_a | mask_b))
        lane_mask |= mask_a | mask_b
        stats_a = _surface_stats(img_u8, lum, mask_a)
        stats_b = _surface_stats(img_u8, lum, mask_b)
        mean_a = stats_a["luminance"]["mean"]
        mean_b = stats_b["luminance"]["mean"]
        count_a = int(mask_a.sum())
        count_b = int(mask_b.sum())
        all_regs = regs_a + regs_b + lane_regs
        regids = [r["id"] for r in all_regs]
        q = regs_a[0].get("question", "How do the two sides of this annotated boundary compare?")
        conf = min(float(r.get("confidence", 0.65)) for r in all_regs) * 0.85
        high_side = side_a if mean_a >= mean_b else side_b
        low_side = side_b if mean_a >= mean_b else side_a
        high = max(mean_a, mean_b)
        low = min(mean_a, mean_b)
        value = {
            "side_order_alphabetical": [side_a, side_b],
            "mean_relative_luminance": {side_a: float(mean_a), side_b: float(mean_b)},
            "luminance_step_absolute": float(abs(mean_a - mean_b)),
            "luminance_ratio_high_over_low": float(high / max(low, 1e-12)),
            f"luminance_ratio_{side_a}_over_{side_b}": float(mean_a / max(mean_b, 1e-12)),
            "brighter_side": high_side,
            "darker_side": low_side,
            "mean_linear_rgb": {side_a: stats_a["mean_linear_rgb"], side_b: stats_b["mean_linear_rgb"]},
            "luminance_normalized_rgb": {
                side_a: stats_a["luminance_normalized_rgb"],
                side_b: stats_b["luminance_normalized_rgb"],
            },
            "blue_over_red": {side_a: stats_a["blue_over_red"], side_b: stats_b["blue_over_red"]},
            "green_over_red": {side_a: stats_a["green_over_red"], side_b: stats_b["green_over_red"]},
            "blue_over_red_delta_b_minus_a": float(stats_b["blue_over_red"] - stats_a["blue_over_red"]),
            "green_over_red_delta_b_minus_a": float(stats_b["green_over_red"] - stats_a["green_over_red"]),
            "luminance_normalized_rgb_delta_b_minus_a": [
                float(stats_b["luminance_normalized_rgb"][i] - stats_a["luminance_normalized_rgb"][i]) for i in range(3)
            ],
            "sample_count_by_side": {side_a: count_a, side_b: count_b},
        }
        out.append(
            measurement(
                f"boundary_step_{group}",
                q,
                "boundary_luminance_colour_step",
                regids,
                "Mean relative luminance and exact-sRGB linear channel means are measured in the union of strips on each side of the annotated boundary. Ratios and steps are direct combinations of those means; no physical material constant is inferred.",
                "relative luminance; dimensionless ratios; linear channel values",
                value,
                count_a + count_b,
                conf,
                assumptions=["the two thin strips sit immediately on their labelled sides of one boundary"],
                limitations=["local shading and texture variation inside each strip contribute to the means as well as the class difference"],
            )
        )

        prof, reason = _transition_profile(lum, lane_mask, mask_a, mask_b)
        if prof is None:
            out.append(
                unavailable(
                    f"boundary_transition_width_{group}",
                    f"Over what image-plane width does luminance transition across the {group} boundary?",
                    reason,
                    regions=regids,
                    kind="boundary_transition_width",
                )
            )
        else:
            prof["endpoint_side_names"] = {"side_a": side_a, "side_b": side_b}
            out.append(
                measurement(
                    f"boundary_transition_width_{group}",
                    f"Over what image-plane width does luminance transition across the {group} boundary?",
                    "boundary_transition_width",
                    regids,
                    "The first PCA axis of each long thin strip estimates the boundary tangent; lane pixels are projected onto the oriented perpendicular of their mean tangent, binned at about 1 px spacing, medianed, and fitted with a weighted monotone isotonic profile. The reported width is the distance between the 10% and 90% crossings of the two strip-median endpoint luminance levels.",
                    "image-plane pixels projected perpendicular to the annotated strips",
                    prof,
                    int(prof["projection_lane_pixel_count"]),
                    conf * 0.85,
                    assumptions=["the annotated strips are elongated parallel to the local boundary, so their PCA tangent approximates that boundary"],
                    limitations=[
                        "image-plane pixels are not physical sizes and change meaning with depth and magnification",
                        "surface texture and illumination gradients can broaden the monotone transition even when the material edge itself is sharp",
                        "the projection bin width is about 1 px, so widths near or below width_quantization_limit_px are resolution-limited rather than exact subpixel measurements",
                    ],
                )
            )


def _comparison_measurements(img_u8, annotation, ctx, out):
    lum, masks = ctx["lum"], ctx["masks"]
    groups = defaultdict(lambda: defaultdict(list))
    for reg in _regions(annotation, "comparison_patch"):
        attrs = reg.get("attributes", {})
        group = attrs.get("compare_group")
        side = attrs.get("compare_side")
        if group and side:
            groups[group][side].append(reg)

    for group, side_map in sorted(groups.items()):
        if len(side_map) < 2:
            continue
        sides = sorted(side_map)
        side_a, side_b = sides[0], sides[1]
        regs_a, regs_b = side_map[side_a], side_map[side_b]
        mask_a = _union_masks(masks, regs_a)
        mask_b = _union_masks(masks, regs_b)
        stats_a = _surface_stats(img_u8, lum, mask_a)
        stats_b = _surface_stats(img_u8, lum, mask_b)
        mean_a = stats_a["luminance"]["mean"]
        mean_b = stats_b["luminance"]["mean"]
        count_a = int(mask_a.sum())
        count_b = int(mask_b.sum())
        attrs = dict(regs_a[0].get("attributes", {}))
        q = attrs.get("measurement_question") or regs_a[0].get("question", "How do these paired regions compare?")
        high_side = side_a if mean_a >= mean_b else side_b
        low_side = side_b if mean_a >= mean_b else side_a
        value = {
            "side_order_alphabetical": [side_a, side_b],
            "mean_relative_luminance": {side_a: float(mean_a), side_b: float(mean_b)},
            "median_relative_luminance": {
                side_a: float(stats_a["luminance"]["median"]),
                side_b: float(stats_b["luminance"]["median"]),
            },
            "luminance_ratio_high_over_low": float(max(mean_a, mean_b) / max(min(mean_a, mean_b), 1e-12)),
            f"luminance_ratio_{side_a}_over_{side_b}": float(mean_a / max(mean_b, 1e-12)),
            "brighter_side": high_side,
            "darker_side": low_side,
            "mean_linear_rgb": {side_a: stats_a["mean_linear_rgb"], side_b: stats_b["mean_linear_rgb"]},
            "luminance_normalized_rgb": {
                side_a: stats_a["luminance_normalized_rgb"],
                side_b: stats_b["luminance_normalized_rgb"],
            },
            "blue_over_red": {side_a: stats_a["blue_over_red"], side_b: stats_b["blue_over_red"]},
            "green_over_red": {side_a: stats_a["green_over_red"], side_b: stats_b["green_over_red"]},
            "hsv_like_saturation_mean": {
                side_a: stats_a["saturation"]["mean"],
                side_b: stats_b["saturation"]["mean"],
            },
            "hsv_like_saturation_p90": {
                side_a: stats_a["saturation"]["p90"],
                side_b: stats_b["saturation"]["p90"],
            },
            "channel_spread_over_rgb_sum_mean": {
                side_a: stats_a["saturation"]["channel_spread_mean"],
                side_b: stats_b["saturation"]["channel_spread_mean"],
            },
            "channel_spread_over_rgb_sum_p90": {
                side_a: stats_a["saturation"]["channel_spread_p90"],
                side_b: stats_b["saturation"]["channel_spread_p90"],
            },
            "sample_count_by_side": {side_a: count_a, side_b: count_b},
        }
        same_cover = attrs.get("same_cover")
        assumptions = ["paired polygons represent the sides named in their annotations"]
        if same_cover is not None:
            assumptions.append(f"annotator marked same_cover={bool(same_cover)} for this pair")
        regids = [r["id"] for r in regs_a + regs_b]
        conf = min(float(r.get("confidence", 0.65)) for r in regs_a + regs_b) * 0.9
        out.append(
            measurement(
                f"paired_comparison_{group}",
                q,
                "paired_luminance_colour_comparison",
                regids,
                "All patches annotated for each side are unioned. Means use exact-sRGB linearized channels and relative display luminance. Saturation is reported both as HSV-like (max-min)/max and as the less noise-amplified (max-min)/(R+G+B), both on display-encoded pixels. Ratios are direct mean combinations.",
                "relative luminance; dimensionless ratios; linear channel values; dimensionless display-encoded saturation/channel spread",
                value,
                count_a + count_b,
                conf,
                assumptions=assumptions,
                limitations=[
                    "a patch mean includes background vegetation or atmosphere unless the annotated surface fills the patch",
                    "display-referred colour direction is not an illuminant or material estimate",
                ],
            )
        )


def _sky_measurements(annotation, ctx, out):
    lum, masks = ctx["lum"], ctx["masks"]
    for reg in _regions(annotation, "sky_patch"):
        rid = reg["id"]
        try:
            grad = vertical_gradient(lum, masks[rid])
            ls = luminance_summary(lum, masks[rid])
        except ValueError as e:
            out.append(unavailable(f"sky_luminance_gradient_{rid}", reg["question"], str(e), regions=[rid], kind="vertical_gradient"))
            continue
        out.append(
            measurement(
                f"sky_luminance_gradient_{rid}",
                reg["question"],
                "vertical_luminance_gradient",
                [rid],
                "Median luminance of each image row inside the sky polygon is fitted by least squares against normalized image row position. The summary mean and percentiles come from the same mask.",
                "relative luminance per full image height; relative luminance",
                {
                    "slope_per_image_height": grad["slope_per_image_height"],
                    "top_intercept": grad["top_intercept"],
                    "row_count": grad["row_count"],
                    "mean": ls["mean"],
                    "p5": ls["p5"],
                    "p95": ls["p95"],
                },
                int(grad["sample_count"]),
                0.85 * float(reg.get("confidence", 0.7)),
                assumptions=["the polygon is dominated by blue sky rather than cloud or terrain; any residual thin haze is part of the measured sky signal"],
                limitations=[
                    "image rows are not elevation angles; this is a composition-local display-luminance gradient",
                    "thin haze, vignetting and lens/background compression can contribute to the fitted slope",
                ],
            )
        )


def _realness_elements(stem):
    common = []
    if stem == "sunbeams-over-green-mountain-valley":
        common = [
            "crepuscular shafts fan geometrically from an occluded sun and have soft, unequal edges rather than uniform triangular brightness",
            "the shaft origin is a blinding cloud gap with darker adjacent cloud masses, so the beam contrast is as much cloud occlusion as atmospheric scattering",
            "aerial haze compresses contrast in the valley while leaving larger landform and forest structure visible",
            "foreground meadow has fibrous grass and seed-head structure at several scales; distant terrain retains broad clumps even as fine detail weakens",
            "rock and scree interrupt the vegetation in jagged patches rather than following a clean material mask",
            "illumination on the slopes is patchy from cloud shadow, so neighbouring areas of similar cover carry different luminance",
        ]
    elif stem == "gravel-trail-through-ridgeline-meadow":
        common = [
            "the trail is a mixture of fine gravel, larger stones and embedded rock slabs rather than one repeated grain size",
            "rock slab edges are irregular, partly buried and partly overgrown, with gravel packed against them",
            "meadow colour is patchy yellow-green and organized in clumps of grass, shrubs and conifer saplings rather than a uniform green carpet",
            "yellow flowers are sparse high-saturation accents on stems above the grass rather than a continuous flower texture",
            "the trail narrows and loses pixel detail with depth, but stones and edge irregularity remain visible well into the midground",
            "distant forest reads as clumped individual trees and shaded masses, not as flat noise",
        ]
    elif stem == "alpine-wildflower-meadow-and-snowy-peak":
        common = [
            "blue lupine spikes form clumped bands and vertical accents above the foliage; their colour separation is strong even though each patch contains green leaves",
            "white seed heads and a few pink/purple flower spikes break up the blue-and-green meadow palette",
            "boulder and scree fields are porous: grass and flowers grow between rocks instead of ending at a binary boundary",
            "conifers cluster around rock breaks, shaded hollows and the upper meadow edge rather than being evenly distributed",
            "snow patches on the distant peak are irregular interlocking shapes beside rock and glacier texture",
            "the peak retains large-scale fracture, glacier and snow structure while atmospheric haze suppresses fine contrast",
        ]
    elif stem == "sunlit-alpine-cliffs-and-wildflowers":
        common = [
            "sunlit cliff planes are warm orange while shadowed planes fall to cooler grey-brown, with fractures and ledges crossing the colour change",
            "grass and scree follow the diagonal slope in elongated streaks beneath the cliffs rather than forming a random uniform carpet",
            "the rock-to-slope boundary is long, crisp in places and irregular where talus and vegetation invade it",
            "foreground yellow flowers and grass are blurred by shallow depth of field, so photographic nearness does not automatically mean fine detail",
            "the lower slope is occluded by overlapping conifer masses, producing layered dark silhouettes against the lit meadow",
            "small shrubs and stones punctuate the sunlit grass slope at several sizes",
        ]
    return common


def analyze(img_u8, annotation, meta):
    ctx = prepare(img_u8, annotation)
    out = []
    _detail_measurements(annotation, ctx, out)
    _coverage_measurements(annotation, ctx, out)
    _boundary_measurements(img_u8, annotation, ctx, out)
    _comparison_measurements(img_u8, annotation, ctx, out)
    _sky_measurements(annotation, ctx, out)

    stem = os.path.splitext(os.path.basename(annotation.get("image", {}).get("file", "")))[0]
    if stem == "sunbeams-over-green-mountain-valley":
        out.append(
            unavailable(
                "physical_shaft_illuminance",
                "What physical illuminance increase does the light shaft produce?",
                "The PNG is display-referred and exposure-processed; it supports relative luminance ratios inside the image but no calibrated illuminance or physical light level.",
                regions=[r["id"] for r in annotation["regions"] if r.get("attributes", {}).get("compare_group") == "shaft_mid_valley"],
                kind="physical_light_measurement",
            )
        )
    out.append(
        unavailable(
            "physical_ground_area_coverage",
            "What physical ground area is covered by each vegetation class?",
            "The annotations support dimensionless image-region fractions only. Without calibrated camera intrinsics, terrain geometry and depth scale, image coverage cannot be converted to physical area.",
            regions=[r["id"] for r in annotation["regions"] if _role(r) in ("terrain_region", "cover_patch")],
            kind="physical_area",
        )
    )
    return {"measurements": out, "realness_elements": _realness_elements(stem)}
