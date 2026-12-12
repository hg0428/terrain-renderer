"""Group 4 measurements: waterfall, coastal cliffs, dynamic fog.

Themes across the three images:
- foam/whitewater coverage within nested water-body masks, foam-vs-water
  luminance ratio and colour direction
- spray/mist volume luminance against shadowed rock, and the pixel width of
  mist boundary transitions measured with profile strips crossing the edge
- occlusion contrast: dark rocks silhouetted against bright water/mist/foam
- water detail by octave scale via detail_at_scales
- directional streak texture: luminance structure function along vs across
  the annotated flow direction (the question is rotated, not the image)

Module-local helpers implement the boundary-profile and directional-structure
math; shared primitives come from refstudy.stats. Depth is ordinal only; no
physical distances, light levels or material constants are inferred.
"""

import numpy as np

from ..api import measurement, prepare, unavailable
from ..stats import (
    chroma_ratio,
    detail_at_scales,
    luminance_summary,
    vertical_gradient,
)

# ---------------------------------------------------------------------------
# module-local helpers
# ---------------------------------------------------------------------------


def _stem(annotation):
    return annotation["image"]["file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]


def _clean_detail(detail):
    """Strip scales whose support window did not fit inside the region.

    detail_at_scales yields NaN for those; the validator rejects NaN in
    measurement values, so unsupported scales are dropped and reported.
    """
    rms = detail["rms_by_scale"]
    keep = {s: v for s, v in rms.items() if np.isfinite(v)}
    dropped = sorted(int(s) for s in rms if s not in keep)
    counts = {s: detail["sample_count_by_scale"][s] for s in keep}
    return keep, counts, dropped


def _detail_measurement(mid, question, ctx, rid, scales=(2, 4, 8, 16, 32), confidence=0.7, extra_method="", limitations=None):
    lum, masks = ctx["lum"], ctx["masks"]
    d = detail_at_scales(lum, masks[rid], scales=scales)
    rms, counts, dropped = _clean_detail(d)
    if not rms:
        return unavailable(mid, question, f"no octave window fitted inside region {rid!r}", regions=[rid], kind="detail_spectrum")
    peak = max(rms, key=lambda s: rms[s])
    mean_lum = float(lum[masks[rid]].mean())
    value = {
        "rms_by_scale": rms,
        "rms_over_region_mean_by_scale": {s: rms[s] / max(mean_lum, 1e-12) for s in rms},
        "region_mean_luminance": mean_lum,
        "sample_count_by_scale": counts,
        "peak_scale_px": int(peak),
        "dropped_scales_no_support": dropped,
    }
    method = (
        "Difference-of-boxes octave band energy (detail_at_scales): RMS of boxmean_s - boxmean_2s "
        "over anchors whose 2s window lies fully inside the region."
    ) + extra_method
    return measurement(
        mid,
        question,
        "detail_spectrum",
        [rid],
        method,
        "relative luminance (dimensionless); scales in px",
        value,
        ctx["counts"][rid],
        confidence,
        limitations=limitations or [],
    )


def _edge_profile(lum, mask, orientation):
    """Mean-luminance profile along the long axis of a thin strip mask.

    vertical strip: average across x per row (profile runs down the rows);
    horizontal strip: average across y per column. Entries need at least 4
    masked pixels. Returns (positions_px, values, sample_count).
    """
    h, w = mask.shape
    out = []
    if orientation == "vertical":
        for y in range(h):
            xs = mask[y]
            n = int(xs.sum())
            if n >= 4:
                out.append((y + 0.5, float(lum[y][xs].mean()), n))
    else:
        for x in range(w):
            ys = mask[:, x]
            n = int(ys.sum())
            if n >= 4:
                out.append((x + 0.5, float(lum[:, x][ys].mean()), n))
    if not out:
        return np.array([]), np.array([]), 0
    pos = np.array([r[0] for r in out])
    val = np.array([r[1] for r in out])
    cnt = int(sum(r[2] for r in out))
    return pos, val, cnt


def _boundary_softness(mid, question, ctx, rid, orientation, confidence, inside_desc, outside_desc, extra_limitations=None):
    """Transition width in px across an edge-crossing strip.

    Method: mean luminance profile along the strip; endpoints are the means of
    the first and last fifths of the profile; the profile is normalised to
    [0,1] on those endpoints and the width between the 10% and 90% crossings
    (linear interpolation) is the boundary softness. Monotonicity — the
    fraction of adjacent steps going in the dominant direction — is reported
    so a bumpy or contaiminated profile shows itself.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    pos, val, cnt = _edge_profile(lum, masks[rid], orientation)
    if pos.size < 10:
        return unavailable(mid, question, f"profile across {rid!r} has only {pos.size} samples along the strip", regions=[rid], kind="edge_softness")
    fifth = max(int(round(pos.size / 5)), 2)
    start = float(val[:fifth].mean())
    end = float(val[-fifth:].mean())
    span = end - start
    if abs(span) < 0.005:
        return unavailable(
            mid,
            question,
            f"endpoints of the strip differ by only {abs(span):.4f} relative luminance — no transition to measure",
            regions=[rid],
            kind="edge_softness",
        )
    norm = (val - start) / span
    # norm runs 0 -> 1 by construction, so the dominant direction is always up;
    # monotonicity is the fraction of adjacent steps that rise (or stay flat)
    steps = (np.sign(np.diff(norm)) == 1.0) | (np.diff(norm) == 0)
    monotonicity = float(steps.mean()) if steps.size else 1.0

    def _crossing(level):
        for i in range(len(norm) - 1):
            a, b = norm[i], norm[i + 1]
            if (a - level) * (b - level) <= 0 and a != b:
                t = (level - a) / (b - a)
                return float(pos[i] + t * (pos[i + 1] - pos[i]))
        return None

    c10, c90 = _crossing(0.1), _crossing(0.9)
    if c10 is None or c90 is None:
        return unavailable(
            mid,
            question,
            "normalised profile never crosses both the 10% and 90% levels — the strip does not capture a full transition",
            regions=[rid],
            kind="edge_softness",
        )
    width = abs(c90 - c10)
    ratio = max(start, end) / max(min(start, end), 1e-12)
    value = {
        "transition_width_10_to_90_px": width,
        "profile_length_px": float(pos[-1] - pos[0]),
        "endpoint_start_mean": start,
        "endpoint_end_mean": end,
        "endpoint_luminance_ratio": ratio,
        "monotonicity": monotonicity,
        "orientation": orientation,
    }
    return measurement(
        mid,
        question,
        "edge_softness",
        [rid],
        "Mean-luminance profile along the strip axis; endpoints from the first/last fifths; width between the 10% and 90% crossings of the normalised profile, linearly interpolated. A hard step scores ~2 px; a soft volumetric boundary scores its true transition width.",
        "pixels (width); endpoints in relative luminance (dimensionless)",
        value,
        cnt,
        confidence,
        assumptions=[f"strip starts in {outside_desc} and ends in {inside_desc} (or vice versa); the edge crosses the strip once"],
        limitations=["single photograph; the profile includes any surface texture inside the strip", "monotonicity below ~0.8 means texture contaminates the edge signal"]
        + (extra_limitations or []),
    )


def _shifted_diffs(lum, mask, dx, dy):
    """Absolute luminance differences for pixel pairs offset by (dx, dy),
    restricted to pairs where BOTH endpoints lie inside the mask."""
    h, w = lum.shape
    xs0, xs1 = max(0, -dx), min(w, w - dx)
    ys0, ys1 = max(0, -dy), min(h, h - dy)
    if xs1 <= xs0 or ys1 <= ys0:
        return None, 0
    src = (slice(ys0, ys1), slice(xs0, xs1))
    dst = (slice(ys0 + dy, ys1 + dy), slice(xs0 + dx, xs1 + dx))
    m = mask[src] & mask[dst]
    n = int(m.sum())
    if n == 0:
        return None, 0
    d = np.abs(lum[dst].astype(np.float64) - lum[src].astype(np.float64))
    return d[m], n


def _directional_structure(mid, question, ctx, rid, angle_deg, offsets=(2, 4, 8, 16), confidence=0.6):
    """Luminance structure function along vs across a direction in the image.

    For streaky moving water the streaks are elongated along the flow, so the
    across-flow mean absolute difference should exceed the along-flow one.
    The ratio along/across below 1 is the signature of flow-elongated texture.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    mask = masks[rid]
    a = np.radians(angle_deg)
    u = (np.cos(a), np.sin(a))
    v = (-np.sin(a), np.cos(a))
    per_offset = {}
    total = 0
    for k in offsets:
        entry = {}
        for name, vec in (("along", u), ("across", v)):
            dx = int(round(vec[0] * k))
            dy = int(round(vec[1] * k))
            d, n = _shifted_diffs(lum, mask, dx, dy)
            if d is None or (dx == 0 and dy == 0):
                entry[name] = None
                continue
            entry[name] = {"mean_abs_diff": float(d.mean()), "pairs": n}
            total += n
        if entry.get("along") and entry.get("across") and entry["across"]["mean_abs_diff"] > 1e-12:
            entry["along_over_across"] = entry["along"]["mean_abs_diff"] / entry["across"]["mean_abs_diff"]
        per_offset[str(k)] = entry
    usable = [e["along_over_across"] for e in per_offset.values() if "along_over_across" in e]
    if not usable or total == 0:
        return unavailable(mid, question, f"no valid offset pixel pairs inside {rid!r}", regions=[rid], kind="directional_texture")
    value = {
        "direction_deg_cw_from_plus_x": float(angle_deg),
        "per_offset_px": per_offset,
        "mean_along_over_across": float(np.mean(usable)),
    }
    return measurement(
        mid,
        question,
        "directional_texture",
        [rid],
        "Mean absolute luminance difference of pixel pairs offset by k px along vs across the annotated direction, both endpoints inside the region; offsets rounded to nearest integer pixels. Ratio < 1 means texture varies faster across the direction than along it (elongated structure).",
        "mean absolute difference in relative luminance (dimensionless); ratio dimensionless",
        value,
        total,
        confidence,
        assumptions=["annotated direction is close to the true streak axis (visual estimate)"],
        limitations=["nearest-pixel rounding of diagonal offsets; isotropic noise floor untreated", "long-exposure streaks are time-integrated, not instantaneous flow"],
    )


def _ratio_pair(mid, question, ctx, bright_id, dark_id, kind, confidence, assumptions=None, limitations=None):
    """Occlusion-contrast style measurement: how deep the darks go against the lights.

    Reports the ratio of means and of medians plus the dark region's deep
    percentiles, so both the typical and the extreme contrast are visible.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    hi = luminance_summary(lum, masks[bright_id])
    lo = luminance_summary(lum, masks[dark_id])
    value = {
        "ratio_of_means": float(hi["mean"] / max(lo["mean"], 1e-12)),
        "ratio_of_medians": float(hi["median"] / max(lo["median"], 1e-12)),
        "bright_mean": hi["mean"],
        "bright_p5": hi["p5"],
        "dark_mean": lo["mean"],
        "dark_median": lo["median"],
        "dark_p25": lo["p25"],
        "dark_p5": lo["p5"],
    }
    return measurement(
        mid,
        question,
        kind,
        [bright_id, dark_id],
        "Ratio of mean and of median relative display luminance between the two labelled regions; dark-region percentiles show how deep the occlusion shadow goes.",
        "dimensionless ratio of relative luminance",
        value,
        hi["sample_count"] + lo["sample_count"],
        confidence,
        assumptions=assumptions or [],
        limitations=limitations or [],
    )


def _chroma_measurement(mid, question, img_u8, ctx, rid, confidence, note=""):
    cm = chroma_ratio(img_u8, ctx["masks"][rid])
    value = {
        "mean_rgb_linear": cm["mean_rgb"],
        "blue_over_red": cm["blue_over_red"],
        "green_over_red": cm["green_over_red"],
    }
    return measurement(
        mid,
        question,
        "chromatic_direction",
        [rid],
        "Mean linearized channel values inside the region; ratios of blue and green over red. " + note,
        "dimensionless channel ratios in linear light",
        value,
        cm["sample_count"],
        confidence,
    )


def _directional_scan(mid, question, ctx, rid, offset_px=8, angles=range(0, 180, 10), confidence=0.55):
    """Scan the along/across structure ratio over candidate axes — measure the
    streak direction instead of guessing it.

    For each candidate axis angle a (degrees clockwise from +x), compute the
    mean absolute luminance difference of pixel pairs offset by `offset_px`
    along a versus across a. Elongated texture reads as a minimum of this
    ratio at the streak axis. Reports the full curve so a flat (isotropic)
    or ambiguous result is visible as one.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    mask = masks[rid]
    curve = {}
    total = 0
    for a in angles:
        ar = np.radians(a)
        u = (np.cos(ar), np.sin(ar))
        v = (-np.sin(ar), np.cos(ar))
        entry = {}
        npairs = 0
        for name, vec in (("along", u), ("across", v)):
            dx = int(round(vec[0] * offset_px))
            dy = int(round(vec[1] * offset_px))
            if dx == 0 and dy == 0:
                entry = None
                break
            d, n = _shifted_diffs(lum, mask, dx, dy)
            if d is None or n < 200:
                entry = None
                break
            entry[name] = float(d.mean())
            npairs += n
        if entry and entry["across"] > 1e-12:
            curve[str(a)] = round(entry["along"] / entry["across"], 4)
            total += npairs
    if not curve:
        return unavailable(mid, question, f"no valid offset pairs inside {rid!r}", regions=[rid], kind="directional_texture")
    amin = min(curve, key=lambda a: curve[a])
    amax = max(curve, key=lambda a: curve[a])
    value = {
        "ratio_along_over_across_by_angle_deg": curve,
        "offset_px": offset_px,
        "min_ratio_angle_deg": int(amin),
        "min_ratio": curve[amin],
        "max_ratio_angle_deg": int(amax),
        "max_ratio": curve[amax],
        "anisotropy_strength": curve[amax] / max(curve[amin], 1e-12),
    }
    return measurement(
        mid,
        question,
        "directional_texture",
        [rid],
        f"For each candidate axis angle in 10-degree steps, mean absolute luminance difference of pixel pairs offset by {offset_px} px along the axis versus across it (both endpoints inside the region, nearest-integer pixel offsets). A ratio minimum below 1 marks the elongation axis of the texture; the curve depth is the anisotropy strength.",
        "dimensionless ratio of mean absolute luminance differences",
        value,
        total,
        confidence,
        assumptions=["texture elongation axis is constant across the region"],
        limitations=["nearest-pixel rounding of diagonal offsets; coarse scales of the texture are invisible at small offsets"],
    )


def _foam_coverage(mid, question, ctx, foam_ids, body_id, glassy_id, confidence, limitations=None, reference="mean", ref_ids=None):
    """Coverage fraction of foam within a nested water body, two ways.

    1. polygon coverage: area of (union of foam masks AND body) over body area
       — circular by construction and reported only as the annotated upper bound.
    2. luminance-classified coverage: fraction of water-body pixels brighter
       than the midpoint between the foam reference level and the non-foam
       water reference mean — an independent pixel-level estimate.

    reference="mean": foam reference is the foam-region mean — valid when the
    foam polygons are foam-dominated. reference="tail": foam reference is the
    90th percentile of foam-region pixels — valid when foam features are thin
    lines inside diluting polygons, so only the bright tail is actual foam.
    ref_ids: regions the reference level is computed over; defaults to
    foam_ids. When some foam polygons are dilute, pass only the cleanest.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    body = masks[body_id]
    foam_union = np.zeros_like(body)
    for fid in foam_ids:
        foam_union |= masks[fid]
    foam_in = foam_union & body
    n_body = int(body.sum())
    n_foam_in = int(foam_in.sum())
    if n_body == 0 or n_foam_in == 0:
        return unavailable(mid, question, "foam regions do not overlap the water body", regions=list(foam_ids) + [body_id], kind="coverage_fraction")
    ref_union = np.zeros_like(body)
    for rid in (ref_ids or foam_ids):
        ref_union |= masks[rid]
    foam_vals = lum[ref_union]
    foam_mean = float(foam_vals.mean())
    foam_p90 = float(np.percentile(foam_vals, 90))
    glassy_mean = float(lum[masks[glassy_id]].mean())
    foam_level = foam_mean if reference == "mean" else foam_p90
    threshold = 0.5 * (foam_level + glassy_mean)
    classified = float((lum[body] >= threshold).mean())
    value = {
        "polygon_coverage_fraction": n_foam_in / n_body,
        "luminance_classified_coverage_fraction": classified,
        "classification_threshold_luminance": threshold,
        "foam_reference_mode": reference,
        "foam_reference_mean": foam_mean,
        "foam_reference_p90": foam_p90,
        "nonfoam_reference_mean": glassy_mean,
        "foam_level_over_nonfoam_mean_ratio": foam_level / max(glassy_mean, 1e-12),
        "body_pixels": n_body,
        "foam_polygon_pixels_inside_body": n_foam_in,
    }
    return measurement(
        mid,
        question,
        "coverage_fraction",
        sorted(set(list(foam_ids) + list(ref_ids or []) + [body_id, glassy_id])),
        "Nested boolean masks: union of foam regions intersected with the water body over body area (polygon coverage, an annotated upper bound); plus the fraction of water-body pixels brighter than the midpoint between the foam reference level and the non-foam water reference mean (independent pixel-level estimate). Foam reference is the region "
        + ("mean when polygons are foam-dominated." if reference == "mean" else "90th percentile when foam is thin lines inside diluting polygons, so only the bright tail is foam."),
        "fraction of water-surface pixels (dimensionless)",
        value,
        n_body + n_foam_in,
        confidence,
        assumptions=["foam reference regions are foam-bearing; non-foam reference is foam-free"],
        limitations=(limitations or []) + [
            "polygon coverage depends on annotation tightness; the luminance-classified figure is the honest independent estimate",
            "long exposure or glare can brighten non-foam water into the foam class and vice versa",
        ],
    )


def _lum_summary_measurement(mid, question, ctx, rid, confidence, kind="luminance_summary", limitations=None):
    lum, masks = ctx["lum"], ctx["masks"]
    s = luminance_summary(lum, masks[rid])
    value = {k: s[k] for k in ("mean", "median", "p5", "p25", "p75", "p95", "std")}
    return measurement(
        mid,
        question,
        kind,
        [rid],
        "Percentile/mean summary of relative display luminance inside the region.",
        "relative luminance (dimensionless, 1.0 = encoded white)",
        value,
        s["sample_count"],
        confidence,
        limitations=limitations or [],
    )


def _fall_profile(mid, question, ctx, rid, bands=6, confidence=0.65):
    """Median luminance in horizontal bands down a region (e.g. the fall column).

    Complements the linear vertical_gradient: the band means show whether the
    column is uniform, brightening or darkening down its drop.
    """
    lum, masks = ctx["lum"], ctx["masks"]
    mask = masks[rid]
    ys = np.where(mask.any(axis=1))[0]
    if ys.size < bands * 4:
        return unavailable(mid, question, "region too thin vertically for a banded profile", regions=[rid], kind="luminance_profile")
    edges = np.linspace(ys.min(), ys.max() + 1, bands + 1).astype(int)
    out_bands = []
    total = 0
    for i in range(bands):
        band_mask = np.zeros_like(mask)
        band_mask[edges[i]:edges[i + 1], :] = mask[edges[i]:edges[i + 1], :]
        vals = lum[band_mask]
        if vals.size < 8:
            out_bands.append(None)
            continue
        total += int(vals.size)
        out_bands.append({"y0": int(edges[i]), "y1": int(edges[i + 1]), "median": float(np.median(vals)), "mean": float(vals.mean()), "pixels": int(vals.size)})
    out_bands = [b for b in out_bands if b]
    if len(out_bands) < 3:
        return unavailable(mid, question, "fewer than 3 bands carry enough pixels", regions=[rid], kind="luminance_profile")
    means = [b["mean"] for b in out_bands]
    value = {
        "bands_top_to_bottom": out_bands,
        "top_over_bottom_mean_ratio": means[0] / max(means[-1], 1e-12),
        "max_over_min_band_mean": max(means) / max(min(means), 1e-12),
    }
    return measurement(
        mid,
        question,
        "luminance_profile",
        [rid],
        "Region divided into horizontal bands of equal height; mean and median luminance per band, top to bottom. Uniform structure scores max/min near 1.",
        "relative luminance (dimensionless)",
        value,
        total,
        confidence,
    )


# ---------------------------------------------------------------------------
# per-image measurement builders
# ---------------------------------------------------------------------------


def _analyze_fog(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    out = []
    realness = []

    # 1. mist core luminance summary + the dense plume band
    out.append(
        _lum_summary_measurement(
            "mist_core_luminance",
            "How luminous is the dense backlit mist core in the midground?",
            ctx,
            "mist_volume_core",
            0.7,
            limitations=["rock tops approach the lower edge; mist dominates but is not pure"],
        )
    )
    out.append(
        _ratio_pair(
            "plume_band_vs_bank",
            "How much brighter is the dense mist band than the shadowed far bank directly behind it?",
            ctx,
            "mist_plume_band",
            "far_bank_shadow",
            "luminance_ratio",
            0.62,
            limitations=["the bank behind still carries thin mist, so the contrast is a lower bound"],
        )
    )

    # 2. backlit mist glow against shadowed foreground rock
    out.append(
        _ratio_pair(
            "mist_glow_vs_shadowrock",
            "How strongly does the backlit mist glow against the shadowed foreground rock silhouette?",
            ctx,
            "mist_volume_core",
            "foreground_rock_central",
            "luminance_ratio",
            0.72,
            assumptions=["regions represent mist volume and shadowed rock as labelled"],
            limitations=["the mist core is denser than average mist; the ratio is near the upper end for this scene"],
        )
    )

    # 3. mist-veiled rock vs black silhouette rock — how much the veil lightens rock
    out.append(
        _ratio_pair(
            "mistveiled_rock_vs_silhouette_rock",
            "How much lighter is the big mist-veiled midground rock than the un-veiled black silhouette rock?",
            ctx,
            "rock_mistveiled_right",
            "rock_silhouette_right",
            "luminance_ratio",
            0.62,
            limitations=["the two rocks may differ intrinsically in albedo and lighting, not only in veiling"],
        )
    )

    # 4. occlusion contrast: black foreground rock against mirror-bright calm water
    out.append(
        _ratio_pair(
            "occlusion_rock_vs_calmwater",
            "How deep do the darks of the central foreground rock go against the bright calm water beside it?",
            ctx,
            "foreground_calm_water",
            "foreground_rock_central",
            "occlusion_contrast",
            0.72,
        )
    )

    # 5. occlusion contrast: left shadow rocks against sunlit midground water
    out.append(
        _ratio_pair(
            "occlusion_leftrocks_vs_sunlitwater",
            "How deep do the left shadow rocks go against the sunlit water surface?",
            ctx,
            "water_sunlit_midground",
            "foreground_rocks_left",
            "occlusion_contrast",
            0.6,
        )
    )

    # 6. mist edge softness, intrinsic boundary (vertical strip)
    out.append(
        _boundary_softness(
            "mist_edge_softness_vertical",
            "Over how many pixels does luminance rise crossing from thin mist above into the dense mist band?",
            ctx,
            "mist_edge_ramp_vertical",
            "vertical",
            0.6,
            "dense mist band",
            "dark bank seen through thin mist",
        )
    )

    # 7. mist edge endpoint contrast from the strip pair
    if "mist_edge_inside_strip" in masks and "mist_edge_outside_strip" in masks:
        out.append(
            _ratio_pair(
                "mist_edge_endpoint_contrast",
                "What is the luminance contrast between just inside and just outside the dense mist edge?",
                ctx,
                "mist_edge_inside_strip",
                "mist_edge_outside_strip",
                "luminance_ratio",
                0.6,
                limitations=["the outside strip still carries thin mist, so this contrast is a lower bound"],
            )
        )

    # 8. occluding rock edge softness under the mist veil (horizontal strip)
    out.append(
        _boundary_softness(
            "rock_veil_edge_softness",
            "Over how many pixels does luminance fall crossing from bright mist into the black silhouette rock?",
            ctx,
            "rock_veil_ramp_horizontal",
            "horizontal",
            0.55,
            "black silhouette rock",
            "bright misty gap",
            extra_limitations=[
                "the rock edge is diagonal to the strip, so even a perfectly hard occluding edge would ramp over part of the width — the width mixes mist veiling, the rock's curved flank and edge geometry"
            ],
        )
    )

    # 8b. thin foreground wisps vs the open mirror-bright calm water.
    # The naive premise "wisps are brighter than the water" measured FALSE:
    # the wisps drift in a shadowed corridor between the foreground rocks,
    # while the open calm water mirrors the bright backlit fog bank, so the
    # wisp-covered surface is the DARKER of the two (ratio of means < 1).
    # The question is phrased comparatively and the inversion is itself the
    # physically interesting finding: in fog, open calm water is a bright
    # mirror of the fog volume, not a dark reference.
    out.append(
        _ratio_pair(
            "wisp_vs_calmwater",
            "How does the luminance of the thin-wisp-covered foreground water compare to the open mirror-like calm water?",
            ctx,
            "mist_wisp_foreground",
            "foreground_calm_water",
            "luminance_ratio",
            0.5,
            limitations=[
                "the ratio comes out INVERTED (wisp surface darker than the open calm water): the wisps lie in the shadowed corridor between the foreground rocks while the open water mirrors the bright backlit fog bank — read the value as documentation of that inversion, not as a brightening factor",
                "the wisps are thin and the water surface shows through them, so the wisp region luminance is a mixture of wisp and water",
            ],
        )
    )

    # 8c. within-region wisp contrast: the bright wisp streaks against the
    # dark water showing through inside the same corridor. This answers the
    # original spirit of 8b (how much do wisps locally brighten the surface)
    # without relying on a far-away reference region.
    if "mist_wisp_foreground" in masks:
        s = luminance_summary(lum, masks["mist_wisp_foreground"])
        out.append(
            measurement(
                "wisp_local_contrast",
                "How strong is the local luminance contrast between the thin wisp streaks and the dark water showing through them?",
                "luminance_spread_ratio",
                ["mist_wisp_foreground"],
                "Ratio of the p95 to the p25 relative display luminance within the wisp region: the upper percentile rides on the wisp streaks, the lower quartile on the dark water showing through.",
                "dimensionless ratio of relative luminance",
                {
                    "p95_over_p25": float(s["p95"] / max(s["p25"], 1e-12)),
                    "p95": s["p95"],
                    "p25": s["p25"],
                    "median": s["median"],
                    "mean": s["mean"],
                },
                s["sample_count"],
                0.5,
                limitations=[
                    "the wisps and the water are spatially interleaved rather than separable, so the percentiles are a proxy for the two populations, not pure samples of either",
                ],
            )
        )

    # 9-13. detail spectra
    out.append(
        _detail_measurement(
            "detail_mist_core",
            "At what scales does structure live inside the dense mist volume?",
            ctx,
            "mist_volume_core",
            confidence=0.65,
            limitations=["mist partially transparent: rock structure behind contaminates the fine octaves"],
        )
    )
    out.append(
        _detail_measurement(
            "detail_sparkle_water",
            "At what scales does the sun-glitter water band carry its texture?",
            ctx,
            "sparkle_water_band",
            confidence=0.62,
        )
    )
    out.append(
        _detail_measurement(
            "detail_calm_water",
            "At what scales does the calm mirror-like foreground water carry texture?",
            ctx,
            "foreground_calm_water",
            confidence=0.68,
        )
    )
    out.append(
        _detail_measurement(
            "detail_wet_rock_rivulets",
            "At what scales does water streaming over wet rock texture its surface?",
            ctx,
            "wet_rock_rivulets",
            confidence=0.6,
        )
    )
    out.append(
        _detail_measurement(
            "detail_midground_sunlit_water",
            "At what scales does the sunlit midground water surface carry texture?",
            ctx,
            "water_sunlit_midground",
            confidence=0.55,
        )
    )

    # 14. specular spike: how spiky is the glitter band (p95/mean as specular contrast)
    s = luminance_summary(lum, masks["sparkle_water_band"])
    out.append(
        measurement(
            "glitter_specular_spikiness",
            "How spiky are the sun speculars on the distant water sheet compared with its mean?",
            "luminance_distribution",
            ["sparkle_water_band"],
            "Ratio of the 95th percentile to the median luminance inside the glitter band; diffuse surfaces score near 1, glitter scores high.",
            "dimensionless ratio of relative luminance",
            {"p95_over_median": float(s["p95"] / max(s["median"], 1e-12)), "median": s["median"], "p95": s["p95"], "max": s["max"]},
            s["sample_count"],
            0.62,
        )
    )

    # 15. chromatic direction of the backlit mist vs the shadowed rock
    out.append(
        _chroma_measurement(
            "mist_chromatic_direction",
            "Is the backlit mist chromatically warm or neutral against the shadowed rocks?",
            img_u8,
            ctx,
            "mist_volume_core",
            0.65,
        )
    )
    out.append(
        _chroma_measurement(
            "shadowrock_chromatic_direction",
            "What is the chromatic direction of the shadowed foreground rock?",
            img_u8,
            ctx,
            "foreground_rock_central",
            0.65,
        )
    )
    out.append(
        _chroma_measurement(
            "calmwater_chromatic_direction",
            "What colour does the calm water mirror take from the bright mist it reflects?",
            img_u8,
            ctx,
            "foreground_calm_water",
            0.65,
        )
    )

    # 16. sunlit dappled grass vs mist-veiled shadowed bank — illumination ratio eroded two ways
    out.append(
        _ratio_pair(
            "farbank_sun_vs_shade",
            "How does the dappled sunlit grass strip compare in luminance with the mist-veiled shadowed bank?",
            ctx,
            "far_bank_grass_sunlit",
            "far_bank_shadow",
            "luminance_ratio",
            0.55,
            limitations=[
                "the sunlit strip is strongly dappled by tree shade, so its mean is far below true sunlit grass",
                "mist in front of the shadowed bank lifts its luminance; both effects erode the illumination ratio toward 1",
            ],
        )
    )
    # 16b. the dappling itself: spread within the sunlit grass strip
    s = luminance_summary(lum, masks["far_bank_grass_sunlit"])
    out.append(
        measurement(
            "farbank_dapple_spread",
            "How strong is the sun/shade dappling within the sunlit grass strip on the far bank?",
            "luminance_distribution",
            ["far_bank_grass_sunlit"],
            "Spread of luminance inside the dappled strip: p95/p25 ratio and coefficient of variation; uniform lighting scores near 1.",
            "dimensionless ratio of relative luminance",
            {
                "p95_over_p25": float(s["p95"] / max(s["p25"], 1e-12)),
                "std_over_mean": float(s["std"] / max(s["mean"], 1e-12)),
                "mean": s["mean"],
                "p25": s["p25"],
                "p95": s["p95"],
            },
            s["sample_count"],
            0.6,
        )
    )

    # 17. rim-lit boulder vs silhouette rock — how rim light and veil lift a midstream boulder
    out.append(
        _ratio_pair(
            "rimlit_boulder_vs_silhouette",
            "How much lighter is the rim-lit mist-veiled midstream boulder than the foreground silhouette rock?",
            ctx,
            "boulder_midstream_rimlit",
            "foreground_rock_central",
            "luminance_ratio",
            0.6,
        )
    )

    # unavailable: physical mist density and foam coverage
    out.append(
        unavailable(
            "mist_density_physical",
            "How dense is the mist volume physically?",
            "A single display-referred photograph carries no calibrated extinction or droplet density; only ordinal luminance contrasts are measurable.",
        )
    )
    out.append(
        unavailable(
            "foam_coverage_fog",
            "What fraction of the water surface is foam-covered in the fog image?",
            "No aerated whitewater foam is resolvable in this scene: the bright water is sun specular and mirror reflection, not foam, so a foam coverage fraction would be a label error rather than a measurement.",
            kind="coverage_fraction",
        )
    )

    realness.extend(
        [
            "backlit mist glowing against near-black rock silhouettes, with the glow wrapping partially around rock edges",
            "mist-veiled rocks lighten with depth — the same rock material reads mid-grey in the mist band and near-black in the foreground",
            "sun glitter on the distant water sheet is spiky and discontinuous, not a uniform sheen",
            "mist density is lumpy and layered: a dense band hugs the waterline with thinner wisps above and below",
            "calm foreground water mirrors the bright mist, so the brightest water is in the foreground shade, not in the sun",
            "thin mist wisps drift low over the foreground water, detached from the main mist body",
            "wet rock carries sparkling rivulet highlights even inside deep shadow masses",
        ]
    )
    return out, realness


def _analyze_waterfall(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    out = []
    realness = []

    # 1. foam coverage in the rapids water body (nested masks)
    out.append(
        _foam_coverage(
            "foam_coverage_rapids",
            "What fraction of the rapids water surface is foam-covered versus dark glassy?",
            ctx,
            ["foam_rapids_upper"],
            "rapids_water_body",
            "stream_glassy_inflow",
            0.5,
            limitations=["only the upper rapids foam patch nests inside the water body; downstream foam is outside the annotated body"],
        )
    )

    # 2. foam vs adjacent non-foam water luminance ratio, ledge cascade vs pool
    out.append(
        _ratio_pair(
            "foam_vs_pool_luminance",
            "How much brighter is the whitewater foam than the dark glassy pool it falls into?",
            ctx,
            "foam_cascade_impact",
            "pool_dark_glassy",
            "luminance_ratio",
            0.68,
        )
    )

    # 3. foam vs glassy inflow inside the rapids
    out.append(
        _ratio_pair(
            "foam_vs_inflow_luminance",
            "How much brighter is the rapids foam than the smooth water entering the rapids?",
            ctx,
            "foam_rapids_upper",
            "stream_glassy_inflow",
            "luminance_ratio",
            0.55,
        )
    )

    # 4-5. foam chromatic direction vs dark water
    out.append(
        _chroma_measurement(
            "foam_chromatic_direction",
            "Is the whitewater foam chromatically neutral compared with the darker water?",
            img_u8,
            ctx,
            "foam_cascade_impact",
            0.65,
        )
    )
    out.append(
        _chroma_measurement(
            "pool_chromatic_direction",
            "What colour direction does the deep glassy pool carry?",
            img_u8,
            ctx,
            "pool_dark_glassy",
            0.65,
        )
    )

    # 6-9. detail spectra: foam, streaked rapids water, glassy pool, wet rock
    out.append(
        _detail_measurement(
            "detail_foam_impact",
            "At what scales does the cascade-impact foam carry its structure?",
            ctx,
            "foam_cascade_impact",
            scales=(2, 4, 8, 16),
            confidence=0.65,
            limitations=[
                "long exposure: fine texture is time-averaged, so measured scales are the streak scales, not instantaneous bubble scales",
                "coarse octaves in this small region capture the foam fan's brightness envelope (bright core fading outward) as well as true texture",
            ],
        )
    )
    out.append(
        _detail_measurement(
            "detail_foam_rapids",
            "At what scales does the upper rapids foam carry its structure?",
            ctx,
            "foam_rapids_upper",
            confidence=0.55,
        )
    )
    out.append(
        _detail_measurement(
            "detail_rapids_streaks",
            "At what scales does the streaked rapids water concentrate its texture?",
            ctx,
            "rapids_flow_patch",
            confidence=0.55,
        )
    )
    out.append(
        _detail_measurement(
            "detail_pool_glassy",
            "At what scales does the deep glassy pool carry texture?",
            ctx,
            "pool_dark_glassy",
            confidence=0.62,
        )
    )
    out.append(
        _detail_measurement(
            "detail_wet_boulders",
            "At what scales does wet midstream boulder surface carry texture?",
            ctx,
            "midstream_boulders",
            confidence=0.5,
            limitations=["foam threads in the gaps contaminate fine scales"],
        )
    )
    out.append(
        _detail_measurement(
            "detail_stream_tail",
            "At what scales does the slow outflow tail carry texture?",
            ctx,
            "stream_tail_outflow",
            confidence=0.5,
        )
    )

    # 10. occlusion contrast: wet boulders against surrounding foam
    out.append(
        _ratio_pair(
            "occlusion_boulders_vs_foam",
            "How dark do the wet midstream boulders sit against the bright foam threading around them?",
            ctx,
            "foam_rapids_upper",
            "midstream_boulders",
            "occlusion_contrast",
            0.55,
            limitations=["the foam reference is upstream of the boulders rather than adjacent threads; contrast is approximate"],
        )
    )

    # 11. occlusion contrast: cliff rock beside the white fall column
    out.append(
        _ratio_pair(
            "occlusion_cliff_vs_fall",
            "How dark is the cliff rock face against the white waterfall column?",
            ctx,
            "waterfall_column",
            "cliff_rock_falls",
            "occlusion_contrast",
            0.55,
        )
    )

    # 12. waterfall column vertical profile — uniform or structured?
    out.append(
        _fall_profile(
            "waterfall_column_profile",
            "Is the waterfall column uniformly luminous down its drop or structured?",
            ctx,
            "waterfall_column",
            bands=5,
            confidence=0.6,
        )
    )
    try:
        g = vertical_gradient(ctx["lum"], masks["waterfall_column"])
        out.append(
            measurement(
                "waterfall_column_vertical_gradient",
                "Does the waterfall column brighten or darken down its drop?",
                "contrast_slope",
                ["waterfall_column"],
                "Median luminance per image row inside the column, least-squares fit against normalized row position (0 top, 1 bottom of image).",
                "relative luminance per full image height",
                dict(g),
                g["sample_count"],
                0.6,
            )
        )
    except ValueError as e:
        out.append(unavailable("waterfall_column_vertical_gradient", "Does the waterfall column brighten or darken down its drop?", str(e), regions=["waterfall_column"], kind="contrast_slope"))

    # 13. directional streak texture: scan for the elongation axis rather than guessing it
    out.append(
        _directional_scan(
            "rapids_streak_directionality",
            "Along which axis is the long-exposure rapids streak texture elongated, and how strongly?",
            ctx,
            "rapids_flow_patch",
            offset_px=8,
            confidence=0.55,
        )
    )
    out.append(
        _directional_scan(
            "pool_streak_directionality",
            "Along which axis is the faint pool streak texture elongated, and how strongly?",
            ctx,
            "pool_dark_glassy",
            offset_px=8,
            confidence=0.55,
        )
    )
    # 13b. fixed-direction reference against the visually estimated flow axis
    out.append(
        _directional_structure(
            "rapids_streak_flowaxis_reference",
            "Is the rapids texture stronger across the visually estimated flow direction than along it?",
            ctx,
            "rapids_flow_patch",
            20.0,
            confidence=0.45,
        )
    )

    # 14. spray impact zone luminance vs the rock beside it
    out.append(
        _ratio_pair(
            "spray_impact_vs_cliff",
            "How bright is the fall impact zone against the cliff rock beside it?",
            ctx,
            "waterfall_impact_spray",
            "cliff_rock_falls",
            "luminance_ratio",
            0.5,
        )
    )
    out.append(
        unavailable(
            "airborne_spray_separation",
            "How much of the fall-base brightness is airborne spray rather than foamy water?",
            "Long exposure integrates moving water, foam and spray into the same silky brightness; the two cannot be separated pixel-wise in this photograph.",
            regions=["waterfall_impact_spray"],
            kind="unavailable",
        )
    )

    # 15. cascade stream head luminance + lower cascade of the main fall
    out.append(
        _lum_summary_measurement(
            "cascade_head_luminance",
            "How bright is the small cascade feeding the stream compared with the main fall?",
            ctx,
            "cascade_stream_head",
            0.55,
        )
    )
    out.append(
        _ratio_pair(
            "lower_cascade_vs_column",
            "How does the stepped lower cascade compare in luminance with the main fall column?",
            ctx,
            "waterfall_cascade_lower",
            "waterfall_column",
            "luminance_ratio",
            0.5,
            limitations=["the lower cascade region interleaves rock steps with water; its mean is diluted downward"],
        )
    )

    # 16. land cover: flowers vs grass luminance and colour separation
    fl = luminance_summary(lum, masks["flowers_foreground"])
    gr = luminance_summary(lum, masks["grass_meadow_slope"])
    cm_fl = chroma_ratio(img_u8, masks["flowers_foreground"])
    cm_gr = chroma_ratio(img_u8, masks["grass_meadow_slope"])
    out.append(
        measurement(
            "flowers_vs_grass_separation",
            "How do the yellow marsh marigolds separate in luminance and colour from the alpine grass?",
            "landcover_separation",
            ["flowers_foreground", "grass_meadow_slope"],
            "Mean luminance and linear channel ratios in each region; separation is the ratio of means and the difference in red/green direction.",
            "dimensionless ratios in linear light",
            {
                "flowers_mean_luminance": fl["mean"],
                "grass_mean_luminance": gr["mean"],
                "luminance_ratio": fl["mean"] / max(gr["mean"], 1e-12),
                "flowers_blue_over_red": cm_fl["blue_over_red"],
                "grass_blue_over_red": cm_gr["blue_over_red"],
                "flowers_green_over_red": cm_fl["green_over_red"],
                "grass_green_over_red": cm_gr["green_over_red"],
            },
            fl["sample_count"] + gr["sample_count"],
            0.6,
            limitations=["the flower region is flower clumps in grass, not pure petals; separation is diluted"],
        )
    )

    realness.extend(
        [
            "long-exposure water reads as silk: streaks elongated along the flow with cross-flow texture preserved in the foam",
            "whitewater foam is brightest where the water is most agitated — at the cascade impact — and decays downstream into darker glassy water",
            "wet midstream boulders sit near-black against the foam threading around them, reading as occluders even inside the same water body",
            "the waterfall column is not uniform: luminance changes down the drop as the water fans, accelerates and breaks up",
            "yellow marigolds cluster along the stream banks, densest nearest the water",
            "the same stream reads dark and glassy where smooth, bright white where aerated — water brightness is structure, not albedo",
            "distant alpenglow on the high peak while the valley floor sits in diffuse shade — time-of-day coherence",
        ]
    )
    return out, realness


def _analyze_coastal(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    out = []
    realness = []
    icc_note = "ICC profile kCGColorSpaceDisplayP3 treated as sRGB display-referred: luminance and chroma carry a small systematic error"

    # 1. foam coverage in the sea (nested masks, tail reference: wakes are thin lines)
    out.append(
        _foam_coverage(
            "foam_coverage_sea",
            "What fraction of the sea surface carries foam or whitewater?",
            ctx,
            ["foam_wake_long", "foam_wake_boats"],
            "sea_water_body",
            "sea_open_water",
            0.5,
            reference="tail",
            ref_ids=["foam_wake_long", "foam_wake_core"],
            limitations=[
                "foam in this calm scene is boat wakes only; no wave foam is visible even at the cliff base",
                "wake polygons include non-foam sea between the thin foam lines, so the mean is diluted and the bright tail is the foam reference",
                icc_note,
            ],
        )
    )

    # 2. wake foam peak contrast against the sea — tail-based because the lines are thin
    wake_vals = lum[masks["foam_wake_long"]]
    core_vals = lum[masks["foam_wake_core"]]
    sea = luminance_summary(lum, masks["sea_open_water"])
    wake_p90 = float(np.percentile(wake_vals, 90))
    wake_p95 = float(np.percentile(wake_vals, 95))
    value = {
        "wake_p90": wake_p90,
        "wake_p95": wake_p95,
        "wake_core_mean": float(core_vals.mean()),
        "sea_mean": sea["mean"],
        "sea_median": sea["median"],
        "sea_p95": sea["p95"],
        "wake_p95_over_sea_mean": wake_p95 / max(sea["mean"], 1e-12),
        "wake_core_mean_over_sea_mean": float(core_vals.mean()) / max(sea["mean"], 1e-12),
    }
    out.append(
        measurement(
            "wake_foam_peak_contrast",
            "How much brighter is the wake foam than the surrounding sea at its brightest?",
            "luminance_ratio",
            ["foam_wake_long", "foam_wake_core", "sea_open_water"],
            "Upper percentiles of the wake regions against the open-sea mean: the wake lines are 1-3 px wide and anti-aliased, so means are dilution-dominated and the bright tail is the foam.",
            "dimensionless ratio of relative luminance",
            value,
            int(wake_vals.size) + int(core_vals.size) + sea["sample_count"],
            0.6,
            limitations=[icc_note, "the sea itself is bright under overcast sky, so even peak foam contrast is modest"],
        )
    )

    # 3. wake core chromatic direction vs sea chromatic direction
    cm_wake = chroma_ratio(img_u8, masks["foam_wake_core"])
    cm_sea = chroma_ratio(img_u8, masks["sea_open_water"])
    out.append(
        measurement(
            "wake_vs_sea_chromatic_direction",
            "Does the wake foam shift the sea's colour direction toward neutral?",
            "chromatic_direction",
            ["foam_wake_core", "sea_open_water"],
            "Mean linearized channel ratios in the tight wake-core region and open sea; aerated water is expected closer to neutral than the blue-green sea.",
            "dimensionless channel ratios in linear light",
            {
                "wake_blue_over_red": cm_wake["blue_over_red"],
                "sea_blue_over_red": cm_sea["blue_over_red"],
                "wake_green_over_red": cm_wake["green_over_red"],
                "sea_green_over_red": cm_sea["green_over_red"],
            },
            cm_wake["sample_count"] + cm_sea["sample_count"],
            0.5,
            limitations=[icc_note, "wake core is thin and anti-aliased, so even the tight polygon mixes foam with sea"],
        )
    )

    # 4-6. detail spectra: sea, bedded cliff, bare cliff
    out.append(
        _detail_measurement(
            "detail_sea_surface",
            "At what scales does the open sea surface concentrate its texture?",
            ctx,
            "sea_open_water",
            confidence=0.6,
            limitations=[icc_note],
        )
    )
    out.append(
        _detail_measurement(
            "detail_cliff_bedded",
            "At what scales does the horizontally bedded road-cut cliff concentrate its texture?",
            ctx,
            "cliff_roadcut_bedded",
            confidence=0.6,
        )
    )
    out.append(
        _detail_measurement(
            "detail_cliff_bare",
            "At what scales does the bare limestone cliff face concentrate its texture?",
            ctx,
            "cliff_face_bare",
            confidence=0.58,
        )
    )
    out.append(
        _detail_measurement(
            "detail_wake_foam",
            "At what scales does the wake foam carry structure?",
            ctx,
            "foam_wake_long",
            scales=(2, 4, 8),
            confidence=0.45,
        )
    )
    out.append(
        _detail_measurement(
            "detail_forest_mid",
            "At what scales does the mid-distance forest canopy concentrate its texture?",
            ctx,
            "forest_slope_mid",
            confidence=0.6,
        )
    )
    out.append(
        _detail_measurement(
            "detail_forest_foreground",
            "At what scales does the motion-blurred foreground canopy concentrate its texture?",
            ctx,
            "forest_foreground_motion",
            confidence=0.55,
            limitations=["motion blur attenuates fine scales: the spectrum measures blur-filtered texture, not intrinsic canopy"],
        )
    )
    out.append(
        _detail_measurement(
            "detail_sky_cirrus",
            "At what scales does the cirrus sky carry texture?",
            ctx,
            "sky_cirrus",
            confidence=0.65,
        )
    )

    # 7. land-cover luminance separation
    ids = ["villa_white_right", "village_left", "forest_slope_mid", "cliff_face_bare", "sky_cirrus"]
    sums = {rid: luminance_summary(lum, masks[rid]) for rid in ids}
    value = {rid: {"mean": s["mean"], "median": s["median"], "p25": s["p25"], "p75": s["p75"]} for rid, s in sums.items()}
    value["villa_over_forest_mean_ratio"] = sums["villa_white_right"]["mean"] / max(sums["forest_slope_mid"]["mean"], 1e-12)
    value["cliff_over_forest_mean_ratio"] = sums["cliff_face_bare"]["mean"] / max(sums["forest_slope_mid"]["mean"], 1e-12)
    out.append(
        measurement(
            "landcover_luminance_separation",
            "How do village, forest, bare cliff and sky separate in luminance?",
            "landcover_separation",
            ids,
            "Percentile/mean luminance summaries per land-cover class plus ratios of means.",
            "relative luminance (dimensionless)",
            value,
            sum(s["sample_count"] for s in sums.values()),
            0.6,
            limitations=[icc_note, "village and vegetation interleave at this scale, diluting separation"],
        )
    )

    # 8. cliff face vs vegetation contrast (the pair the eye reads)
    out.append(
        _ratio_pair(
            "cliff_vs_forest_contrast",
            "How much brighter is the bare limestone cliff than the forest canopy beside it?",
            ctx,
            "cliff_face_bare",
            "forest_slope_mid",
            "luminance_ratio",
            0.6,
        )
    )

    # 9. aerial perspective series across the receding headlands
    rids = ["ridge_near", "ridge_mid", "ridge_far"]
    rsum = {rid: luminance_summary(lum, masks[rid]) for rid in rids}
    rchr = {rid: chroma_ratio(img_u8, masks[rid]) for rid in rids}
    out.append(
        measurement(
            "aerial_perspective_progression",
            "How do luminance and blue shift progress across the receding headland silhouettes?",
            "atmospheric_perspective",
            rids,
            "Mean luminance and blue/red channel ratio per headland patch in the recession series near -> mid -> far.",
            "relative luminance and dimensionless channel ratio",
            {
                "luminance_mean_near_mid_far": [rsum[r]["mean"] for r in rids],
                "blue_over_red_near_mid_far": [rchr[r]["blue_over_red"] for r in rids],
                "far_over_near_luminance_ratio": rsum["ridge_far"]["mean"] / max(rsum["ridge_near"]["mean"], 1e-12),
            },
            sum(s["sample_count"] for s in rsum.values()),
            0.45,
            limitations=[
                "patches are small and sit on partly different materials (bare rock fraction varies), so material differences contaminate the pure atmospheric signal",
                icc_note,
            ],
        )
    )

    # 10. motion blur directionality in the foreground canopy — scan for the smear axis
    out.append(
        _directional_scan(
            "foreground_motionblur_directionality",
            "Along which axis is the motion-blurred foreground canopy smoothed, and how strongly?",
            ctx,
            "forest_foreground_motion",
            offset_px=8,
            confidence=0.45,
        )
    )

    # 11. sky vertical gradient toward the horizon
    try:
        g = vertical_gradient(ctx["lum"], masks["sky_cirrus"])
        out.append(
            measurement(
                "sky_vertical_gradient",
                "Does the sky brighten toward the horizon in this overcast coastal light?",
                "contrast_slope",
                ["sky_cirrus"],
                "Median luminance per image row inside the sky region, least-squares fit against normalized row position (0 top, 1 bottom of image).",
                "relative luminance per full image height",
                dict(g),
                g["sample_count"],
                0.6,
            )
        )
    except ValueError as e:
        out.append(unavailable("sky_vertical_gradient", "Does the sky brighten toward the horizon?", str(e), regions=["sky_cirrus"], kind="contrast_slope"))

    # 12. spray/mist for the coastal scene
    out.append(
        unavailable(
            "sea_spray_at_cliff_base",
            "Is there wave spray or mist at the cliff base where the sea meets the rock?",
            "The sea is calm in this photograph: no breaking-wave foam or spray is resolvable at the cliff base at 1:1, so there is no spray volume to measure. Atmospheric haze is present instead and is measured by the aerial-perspective series.",
            kind="unavailable",
        )
    )

    realness.extend(
        [
            "boat wakes are the only foam on a calm sea — thin twin lines that brighten and widen behind moving boats, then dissipate",
            "headland silhouettes step back in luminance and blue shift: aerial perspective is ordered by depth, not noise",
            "the road-cut cliff shows horizontal bedding with dark undercut shadows — sedimentary structure at the metre scale read in pixel texture",
            "white village walls sit far above every natural surface in luminance except sky, which is exactly why the village reads as built",
            "foreground canopy is motion-blurred while distant slopes are sharp — a moving-vehicle photograph, and the blur direction is consistent",
            "the sea carries a fine directional ripple texture everywhere, with long dark seam lines crossing it",
            "cirrus texture in the sky is soft and large-scale only, unlike every land surface",
        ]
    )
    return out, realness


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def analyze(img_u8, annotation, meta):
    ctx = prepare(img_u8, annotation)
    stem = _stem(annotation)
    if stem == "dynamic-fog-rising-over-rocky-water":
        out, realness = _analyze_fog(img_u8, annotation, ctx)
    elif stem == "alpine-waterfall-and-wildflower-stream":
        out, realness = _analyze_waterfall(img_u8, annotation, ctx)
    elif stem == "forested-coastal-cliffs-and-village":
        out, realness = _analyze_coastal(img_u8, annotation, ctx)
    else:
        out = [unavailable("unknown_image", "Is this one of the group-4 images?", f"no measurement plan for image stem {stem!r}")]
        realness = []
    return {"measurements": out, "realness_elements": realness}
