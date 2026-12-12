"""Group 5 measurements: forest interiors, forest floor, and wet night alley.

The annotations for this group carry a small role vocabulary in
``attributes.roles``.  Regions can have several roles: ``deep_shadow``,
``mid_shadow`` and ``lit_region`` feed the coloured-shadow comparison;
``highlight`` feeds the highlight percentile/clipping measurement;
``detail_region`` and ``smooth_control`` feed the octave-band detail contrast;
``backlit_foliage`` and ``shaded_foliage`` are the same-class foliage pair;
``wet_reflection``, ``dry_wall`` and ``lamp_core`` feed the alley reflection
comparison.  Alley strips carry ``strip_index`` ordinals, and bloom annuli carry
``bloom_index`` ordinals.  All ordinals are sampling order only.
"""

import os

import numpy as np

from ..api import measurement, prepare, unavailable
from ..color import linearize_srgb
from ..stats import chroma_ratio, detail_at_scales, luminance_summary

DETAIL_SCALES = (2, 4, 8, 16)
NEAR_WHITE_LINEAR = 0.9


def _roles(region):
    return set(region.get("attributes", {}).get("roles", []))


def _ids_with_role(annotation, role):
    return [r["id"] for r in annotation["regions"] if role in _roles(r)]


def _regions_with_role(annotation, role):
    return [r for r in annotation["regions"] if role in _roles(r)]


def _union_mask(masks, ids):
    if not ids:
        return None
    out = np.zeros_like(masks[ids[0]], dtype=bool)
    for rid in ids:
        out |= masks[rid]
    return out


def _confidence(annotation, ids, floor=0.5):
    vals = []
    by_id = {r["id"]: r for r in annotation["regions"]}
    for rid in ids:
        if rid in by_id:
            vals.append(float(by_id[rid].get("confidence", floor)))
    if not vals:
        return floor
    # Region confidence is annotator confidence, not measurement precision.  Use
    # the mean but never claim more confidence than the weakest essential region
    # plus a small margin for aggregation.
    return float(min(0.9, 0.5 * (sum(vals) / len(vals)) + 0.5 * min(vals)))


def _lum_pack(summary):
    return {
        "mean": float(summary["mean"]),
        "p5": float(summary["p5"]),
        "p50": float(summary["p50"]),
        "p75": float(summary["p75"]),
        "p95": float(summary["p95"]),
        "max": float(summary["max"]),
        "std": float(summary["std"]),
    }


def _chroma_pack(chroma):
    return {
        "mean_rgb_linear": [float(x) for x in chroma["mean_rgb"]],
        "blue_over_red": float(chroma["blue_over_red"]),
        "green_over_red": float(chroma["green_over_red"]),
    }


def _clip_stats(img_u8, lum, mask):
    vals = lum[mask]
    n = int(vals.size)
    if n == 0:
        raise ValueError("empty clipping sample")
    px = img_u8[mask]
    return {
        "fraction_lum_over_0p9": float(np.count_nonzero(vals > NEAR_WHITE_LINEAR) / n),
        "fraction_lum_at_least_0p999": float(np.count_nonzero(vals >= 0.999) / n),
        "fraction_any_channel_255": float(np.count_nonzero(np.any(px == 255, axis=1)) / n),
        "fraction_all_channels_at_least_254": float(np.count_nonzero(np.all(px >= 254, axis=1)) / n),
    }


def _shadow_colour_measurement(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    deep_ids = _ids_with_role(annotation, "deep_shadow")
    mid_ids = _ids_with_role(annotation, "mid_shadow")
    lit_ids = _ids_with_role(annotation, "lit_region")
    if not (deep_ids and mid_ids and lit_ids):
        return None

    groups = {"deep_shadow": deep_ids, "mid_shadow": mid_ids, "lit_region": lit_ids}
    packed = {}
    individual = {}
    total_samples = 0
    for class_name, class_ids in groups.items():
        for rid in class_ids:
            mask = masks[rid]
            ls = luminance_summary(lum, mask)
            cr = chroma_ratio(img_u8, mask)
            vals = lum[mask]
            individual[rid] = {
                "shade_class": class_name,
                "luminance": _lum_pack(ls),
                "chroma": _chroma_pack(cr),
                "fraction_lum_below_0p01": float(np.count_nonzero(vals < 0.01) / vals.size),
                "sample_count": int(mask.sum()),
            }
    for name, ids in groups.items():
        mask = _union_mask(masks, ids)
        ls = luminance_summary(lum, mask)
        cr = chroma_ratio(img_u8, mask)
        vals = lum[mask]
        packed[name] = {
            "luminance": _lum_pack(ls),
            "chroma": _chroma_pack(cr),
            "fraction_lum_below_0p01": float(np.count_nonzero(vals < 0.01) / vals.size),
            "region_ids": ids,
            "sample_count": int(mask.sum()),
        }
        total_samples += int(mask.sum())

    deep = packed["deep_shadow"]
    mid = packed["mid_shadow"]
    lit = packed["lit_region"]
    contrasts = {
        "deep_over_mid_mean_luminance": deep["luminance"]["mean"] / max(mid["luminance"]["mean"], 1e-12),
        "deep_over_lit_mean_luminance": deep["luminance"]["mean"] / max(lit["luminance"]["mean"], 1e-12),
        "mid_over_lit_mean_luminance": mid["luminance"]["mean"] / max(lit["luminance"]["mean"], 1e-12),
        "deep_blue_over_red_divided_by_mid": deep["chroma"]["blue_over_red"] / max(mid["chroma"]["blue_over_red"], 1e-12),
        "deep_green_over_red_divided_by_mid": deep["chroma"]["green_over_red"] / max(mid["chroma"]["green_over_red"], 1e-12),
        "mid_blue_over_red_divided_by_lit": mid["chroma"]["blue_over_red"] / max(lit["chroma"]["blue_over_red"], 1e-12),
        "mid_green_over_red_divided_by_lit": mid["chroma"]["green_over_red"] / max(lit["chroma"]["green_over_red"], 1e-12),
    }
    value = dict(packed)
    value["contrasts"] = contrasts
    value["individual_regions"] = individual
    ids = deep_ids + mid_ids + lit_ids
    return measurement(
        "shadow_colour_deep_mid_lit",
        "Are shadows neutral, warm, cool or green-biased, and how do deep and open shade differ?",
        "shadow_colour_distribution",
        ids,
        "Exact-sRGB linear luminance and linear channel means are computed for every annotated region and over the union of regions in each shade class. Chroma is reported as blue/red and green/red direction ratios; contrasts divide one class-union ratio by another's.",
        "relative luminance for luminance entries; dimensionless ratios for chroma, fractions and contrasts",
        value,
        total_samples,
        _confidence(annotation, ids, 0.62),
        assumptions=["annotated regions represent deep occluded shade, open/mid shade and lit surfaces as labelled"],
        limitations=[
            "surface albedo differs between the classes, so chroma ratios are colour directions in the photograph, not isolated illumination colour",
            "sparse bright roots, glints and edge pixels remain inside some broad shade annotations; the percentile fields show that contamination rather than hiding it",
            "display-referred 8-bit image; no absolute light level or physical illumination can be inferred",
        ],
    )


def _highlight_measurement(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    regs = _regions_with_role(annotation, "highlight")
    if not regs:
        return None
    entries = []
    all_ids = []
    for reg in regs:
        rid = reg["id"]
        all_ids.append(rid)
        mask = masks[rid]
        ls = luminance_summary(lum, mask)
        entry = {
            "region_id": rid,
            "label": reg["label"],
            "luminance": _lum_pack(ls),
            "p75_over_p95": float(ls["p75"] / max(ls["p95"], 1e-12)),
            "p95_over_max": float(ls["p95"] / max(ls["max"], 1e-12)),
            "sample_count": int(mask.sum()),
        }
        entry.update(_clip_stats(img_u8, lum, mask))
        entries.append(entry)
    union = _union_mask(masks, all_ids)
    ls = luminance_summary(lum, union)
    aggregate = {
        "luminance": _lum_pack(ls),
        "p75_over_p95": float(ls["p75"] / max(ls["p95"], 1e-12)),
        "p95_over_max": float(ls["p95"] / max(ls["max"], 1e-12)),
        "sample_count": int(union.sum()),
    }
    aggregate.update(_clip_stats(img_u8, lum, union))
    value = {
        "near_white_threshold_linear_luminance": NEAR_WHITE_LINEAR,
        "aggregate": aggregate,
        "by_region": entries,
    }
    return measurement(
        "highlight_percentiles_and_clipping",
        "How compressed or clipped are sunbeams, sunlit leaves, lamps and window highlights?",
        "highlight_distribution",
        all_ids,
        "For every highlight region, exact-sRGB linear luminance percentiles are computed directly from masked pixels. Clipping evidence is the fraction with luminance > 0.9, luminance >= 0.999, any encoded channel at 255, and all encoded channels at least 254.",
        "relative luminance for percentiles; dimensionless fractions and ratios otherwise",
        value,
        int(union.sum()),
        _confidence(annotation, all_ids, 0.68),
        assumptions=["highlight polygons isolate the labelled source, sunlit foliage or lit surface reasonably well"],
        limitations=[
            "channel saturation is evidence of output clipping but cannot prove sensor or scene clipping in a processed photograph",
            "small source polygons can include bloom or adjacent surface pixels at their edges",
        ],
    )


def _finite_detail_pack(det):
    rms = {}
    counts = {}
    for key, value in det["rms_by_scale"].items():
        count = int(det["sample_count_by_scale"][key])
        if count > 0 and np.isfinite(value):
            rms[key] = float(value)
            counts[key] = count
    if not rms:
        return None
    return {"rms_by_scale": rms, "sample_count_by_scale": counts}


def _detail_measurement(annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    detail_ids = _ids_with_role(annotation, "detail_region")
    control_ids = _ids_with_role(annotation, "smooth_control")
    if not (detail_ids and control_ids):
        return None

    individual = {}
    for rid in detail_ids + control_ids:
        det = detail_at_scales(lum, masks[rid], scales=DETAIL_SCALES)
        pack = _finite_detail_pack(det)
        if pack is not None:
            individual[rid] = pack

    detail_union = _union_mask(masks, detail_ids)
    control_union = _union_mask(masks, control_ids)
    detail_pack = _finite_detail_pack(detail_at_scales(lum, detail_union, scales=DETAIL_SCALES))
    control_pack = _finite_detail_pack(detail_at_scales(lum, control_union, scales=DETAIL_SCALES))
    if detail_pack is None or control_pack is None:
        return unavailable(
            "fine_silhouette_detail_at_octaves",
            "How much fine-scale energy do forest interiors or textured ground carry relative to a smooth control?",
            "No annotated detail or control region has enough support for the requested octave windows.",
            regions=detail_ids + control_ids,
            kind="detail_spectrum",
        )

    ratios = {}
    normalized_ratios = {}
    detail_mean = float(lum[detail_union].mean())
    control_mean = float(lum[control_union].mean())
    detail_normalized = {}
    control_normalized = {}
    for scale in detail_pack["rms_by_scale"]:
        detail_normalized[scale] = float(detail_pack["rms_by_scale"][scale] / max(detail_mean, 1e-12))
    for scale in control_pack["rms_by_scale"]:
        control_normalized[scale] = float(control_pack["rms_by_scale"][scale] / max(control_mean, 1e-12))
    for scale in detail_pack["rms_by_scale"]:
        if scale in control_pack["rms_by_scale"]:
            ratios[scale] = float(detail_pack["rms_by_scale"][scale] / max(control_pack["rms_by_scale"][scale], 1e-12))
            normalized_ratios[scale] = float(detail_normalized[scale] / max(control_normalized[scale], 1e-12))
    detail_pack = dict(detail_pack)
    control_pack = dict(control_pack)
    detail_pack["mean_luminance"] = detail_mean
    control_pack["mean_luminance"] = control_mean
    detail_pack["rms_over_mean_luminance_by_scale"] = detail_normalized
    control_pack["rms_over_mean_luminance_by_scale"] = control_normalized
    value = {
        "scales_are_box_octaves": [int(s) for s in DETAIL_SCALES],
        "detail_union": detail_pack,
        "smooth_control_union": control_pack,
        "detail_over_control_rms_ratio": ratios,
        "normalized_detail_over_control_ratio": normalized_ratios,
        "individual_regions": individual,
    }
    sample_count = int(detail_union.sum() + control_union.sum())
    return measurement(
        "fine_silhouette_detail_at_octaves",
        "How much fine-scale energy do forest interiors or textured ground carry relative to a smooth control?",
        "detail_spectrum",
        detail_ids + control_ids,
        "Difference-of-boxes octave energy is computed with detail_at_scales at octaves 2, 4, 8 and 16. The detail regions are unioned and compared with the unioned smooth control. Absolute ratios divide RMS detail energy by control RMS; normalized ratios first divide each RMS by its own region mean luminance, separating structure density from brightness.",
        "relative luminance for RMS entries; dimensionless ratios for detail_over_control and normalized entries",
        value,
        sample_count,
        _confidence(annotation, detail_ids + control_ids, 0.65),
        assumptions=["the smooth control is substantially free of the fine occluding structure being measured"],
        limitations=[
            "sample_count is the number of source pixels in the detail and control masks; exact per-scale anchor counts are carried inside the value",
            "the control is an image-region control, not a flat input, so residual gradients and sparse occluders remain possible",
        ],
    )


def _foliage_translucency_measurement(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    back_ids = _ids_with_role(annotation, "backlit_foliage")
    shade_ids = _ids_with_role(annotation, "shaded_foliage")
    if not (back_ids and shade_ids):
        return None
    back_mask = _union_mask(masks, back_ids)
    shade_mask = _union_mask(masks, shade_ids)
    back = luminance_summary(lum, back_mask)
    shade = luminance_summary(lum, shade_mask)
    back_chroma = chroma_ratio(img_u8, back_mask)
    shade_chroma = chroma_ratio(img_u8, shade_mask)
    value = {
        "backlit_foliage": {"luminance": _lum_pack(back), "chroma": _chroma_pack(back_chroma), "sample_count": int(back_mask.sum())},
        "shaded_foliage_same_class": {"luminance": _lum_pack(shade), "chroma": _chroma_pack(shade_chroma), "sample_count": int(shade_mask.sum())},
        "mean_luminance_ratio_backlit_over_shaded": float(back["mean"] / max(shade["mean"], 1e-12)),
        "median_luminance_ratio_backlit_over_shaded": float(back["median"] / max(shade["median"], 1e-12)),
        "p75_luminance_ratio_backlit_over_shaded": float(back["p75"] / max(shade["p75"], 1e-12)),
    }
    ids = back_ids + shade_ids
    return measurement(
        "backlit_vs_shaded_foliage_ratio",
        "How much brighter is backlit or translucent foliage than shaded foliage of the same class?",
        "luminance_ratio",
        ids,
        "Mean, median and p75 relative luminance are computed over the union of the backlit-looking foliage regions and the union of the shaded same-class foliage regions; ratios divide the backlit statistic by the shaded statistic.",
        "dimensionless ratios of relative luminance; chroma entries are dimensionless channel ratios",
        value,
        int(back_mask.sum() + shade_mask.sum()),
        _confidence(annotation, ids, 0.58),
        assumptions=["the two annotated foliage groups are the same broad foliage class and differ mainly in light transport"],
        limitations=[
            "the classification is visual; some shaded or directly lit leaves may remain in either group",
            "a ratio of display luminances is not a transmittance or material measurement",
        ],
    )


def _macro_colour_detail_measurement(annotation, ctx):
    masks = ctx["masks"]
    ids = _ids_with_role(annotation, "macro_colour_detail")
    control_ids = _ids_with_role(annotation, "smooth_control")
    if not (ids and control_ids):
        return None
    # This measurement is specifically for the mushroom/moss image.  It uses
    # the same difference-of-boxes statistic as the luminance detail spectrum,
    # applied independently to linear colour channels and two opponent signals.
    lin = linearize_srgb(np.asarray(ctx.get("img_u8"))[:, :, :3]) if "img_u8" in ctx else None
    if lin is None:
        return None
    signals = {
        "r": lin[:, :, 0],
        "g": lin[:, :, 1],
        "b": lin[:, :, 2],
        "r_minus_g": lin[:, :, 0] - lin[:, :, 1],
        "b_minus_g": lin[:, :, 2] - lin[:, :, 1],
    }
    region_entries = {}
    measure_ids = list(dict.fromkeys(ids))
    surface_samples = 0
    for rid in measure_ids:
        mask = masks[rid]
        surface_samples += int(mask.sum())
        channel_entry = {}
        for cname, plane in signals.items():
            pack = _finite_detail_pack(detail_at_scales(plane, mask, scales=DETAIL_SCALES))
            if pack is not None:
                channel_entry[cname] = pack["rms_by_scale"]
        if channel_entry:
            region_entries[rid] = {
                "rms_by_signal_and_scale": channel_entry,
                "sample_count": int(mask.sum()),
            }
    control_union = _union_mask(masks, control_ids)
    control_entry = {}
    for cname, plane in signals.items():
        pack = _finite_detail_pack(detail_at_scales(plane, control_union, scales=DETAIL_SCALES))
        if pack is not None:
            control_entry[cname] = pack["rms_by_scale"]
    opponent_comparisons = {}
    for rid, entry in region_entries.items():
        comp = {}
        for cname in ("r_minus_g", "b_minus_g"):
            if cname not in entry["rms_by_signal_and_scale"] or cname not in control_entry:
                continue
            comp[cname] = {}
            for scale, value in entry["rms_by_signal_and_scale"][cname].items():
                if scale in control_entry[cname]:
                    comp[cname][scale] = float(value / max(control_entry[cname][scale], 1e-12))
        if comp:
            opponent_comparisons[rid] = comp
    value = {
        "scales_are_box_octaves": [int(s) for s in DETAIL_SCALES],
        "regions": region_entries,
        "smooth_control_union": control_entry,
        "opponent_rms_over_smooth_control": opponent_comparisons,
    }
    return measurement(
        "mushroom_moss_macro_colour_detail",
        "How much fine-scale colour variance do mushroom caps, moss and bark carry compared with a smooth control?",
        "colour_detail_spectrum",
        list(dict.fromkeys(measure_ids + control_ids)),
        "The difference-of-boxes detail statistic is applied independently to linearized R, G, B and to the opponent signals R-G and B-G at octaves 2, 4, 8 and 16 for each annotated macro-detail surface and the smooth control. Opponent comparison entries divide surface RMS by control RMS at the same scale.",
        "linear colour channel value or linear channel difference for RMS entries; dimensionless ratios for comparisons",
        value,
        surface_samples + int(control_union.sum()),
        0.62,
        assumptions=["the annotated cap, moss and bark regions represent the surface classes named by their labels"],
        limitations=[
            "shading variation contributes to channel-band energy as well as intrinsic colour variation",
            "overlapping annotated regions are treated as separate surface samples, so their source-pixel counts are additive in this measurement",
        ],
    )


def _alley_reflection_measurement(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    wet_ids = _ids_with_role(annotation, "wet_reflection")
    dry_ids = _ids_with_role(annotation, "dry_wall")
    lamp_ids = _ids_with_role(annotation, "lamp_core")
    if not (wet_ids and dry_ids and lamp_ids):
        return None
    puddle_ids = _ids_with_role(annotation, "puddle")
    window_ids = [r["id"] for r in annotation["regions"] if "window" in r.get("attributes", {}).get("surface", "")]

    wet_mask = _union_mask(masks, wet_ids)
    dry_mask = _union_mask(masks, dry_ids)
    lamp_mask = _union_mask(masks, lamp_ids)
    wet_sum = luminance_summary(lum, wet_mask)
    dry_sum = luminance_summary(lum, dry_mask)
    wet_chr = chroma_ratio(img_u8, wet_mask)
    dry_chr = chroma_ratio(img_u8, dry_mask)
    lamp_chr = chroma_ratio(img_u8, lamp_mask)

    value = {
        "wet_reflection_union": {
            "luminance": _lum_pack(wet_sum),
            "chroma": _chroma_pack(wet_chr),
            "sample_count": int(wet_mask.sum()),
        },
        "dry_wall_union": {
            "luminance": _lum_pack(dry_sum),
            "chroma": _chroma_pack(dry_chr),
            "sample_count": int(dry_mask.sum()),
        },
        "lamp_core_union": {
            "chroma": _chroma_pack(lamp_chr),
            "clipping": _clip_stats(img_u8, lum, lamp_mask),
            "sample_count": int(lamp_mask.sum()),
        },
        "wet_over_dry_mean_luminance": float(wet_sum["mean"] / max(dry_sum["mean"], 1e-12)),
        "wet_over_dry_p95_luminance": float(wet_sum["p95"] / max(dry_sum["p95"], 1e-12)),
        "wet_blue_over_red_divided_by_lamp": float(wet_chr["blue_over_red"] / max(lamp_chr["blue_over_red"], 1e-12)),
        "wet_green_over_red_divided_by_lamp": float(wet_chr["green_over_red"] / max(lamp_chr["green_over_red"], 1e-12)),
    }
    ids = list(dict.fromkeys(wet_ids + dry_ids + lamp_ids))

    halo_ids = [
        r["id"]
        for r in annotation["regions"]
        if "bloom_ring" in _roles(r) and int(r.get("attributes", {}).get("bloom_index", -1)) == 1
    ]
    if halo_ids:
        hm = _union_mask(masks, halo_ids)
        hc = chroma_ratio(img_u8, hm)
        value["lamp_inner_halo_source_proxy"] = {
            "chroma": _chroma_pack(hc),
            "clipping": _clip_stats(img_u8, lum, hm),
            "sample_count": int(hm.sum()),
        }
        value["wet_blue_over_red_divided_by_lamp_halo"] = float(wet_chr["blue_over_red"] / max(hc["blue_over_red"], 1e-12))
        value["wet_green_over_red_divided_by_lamp_halo"] = float(wet_chr["green_over_red"] / max(hc["green_over_red"], 1e-12))
        ids = list(dict.fromkeys(ids + halo_ids))

    streak_center_ids = [
        r["id"]
        for r in annotation["regions"]
        if "streak_strip" in _roles(r) and int(r.get("attributes", {}).get("strip_index", 999)) == 0
    ]
    if streak_center_ids:
        sm = _union_mask(masks, streak_center_ids)
        ss = luminance_summary(lum, sm)
        sc = chroma_ratio(img_u8, sm)
        value["specular_streak_center_strip"] = {
            "luminance": _lum_pack(ss),
            "chroma": _chroma_pack(sc),
            "clipping": _clip_stats(img_u8, lum, sm),
            "sample_count": int(sm.sum()),
        }
        if "lamp_inner_halo_source_proxy" in value:
            value["streak_center_blue_over_red_divided_by_lamp_halo"] = float(
                sc["blue_over_red"] / max(value["lamp_inner_halo_source_proxy"]["chroma"]["blue_over_red"], 1e-12)
            )
            value["streak_center_green_over_red_divided_by_lamp_halo"] = float(
                sc["green_over_red"] / max(value["lamp_inner_halo_source_proxy"]["chroma"]["green_over_red"], 1e-12)
            )
        ids = list(dict.fromkeys(ids + streak_center_ids))

    if puddle_ids:
        pm = _union_mask(masks, puddle_ids)
        ps = luminance_summary(lum, pm)
        pc = chroma_ratio(img_u8, pm)
        value["puddle_union"] = {
            "luminance": _lum_pack(ps),
            "chroma": _chroma_pack(pc),
            "sample_count": int(pm.sum()),
        }
        value["puddle_over_dry_mean_luminance"] = float(ps["mean"] / max(dry_sum["mean"], 1e-12))
        ids = list(dict.fromkeys(ids + puddle_ids))
    if window_ids:
        wm = _union_mask(masks, window_ids)
        wc = chroma_ratio(img_u8, wm)
        value["window_source_union"] = {"chroma": _chroma_pack(wc), "sample_count": int(wm.sum())}
        value["wet_blue_over_red_divided_by_window"] = float(wet_chr["blue_over_red"] / max(wc["blue_over_red"], 1e-12))
        ids = list(dict.fromkeys(ids + window_ids))

    # Several classes intentionally overlap (most importantly the centre strip
    # lies inside the broad wet-reflection region).  The result-level sample
    # count is therefore the union of source pixels, while each nested class
    # carries its own count.
    total = int(_union_mask(masks, ids).sum())

    return measurement(
        "wet_reflection_vs_dry_wall",
        "How do wet ground reflections compare with the dry wall in luminance and colour direction?",
        "reflection_colour_luminance",
        ids,
        "Wet-reflection, specular-streak-center, puddle, dry-wall, lamp-core, lamp-halo and window-slit masks are unioned within class. Relative-luminance summaries and linear channel direction ratios are measured independently, then wet/dry and wet/source ratios are formed; the halo is a less-clipped source-colour proxy, not the lamp filament itself.",
        "relative luminance for luminance entries; dimensionless ratios for chroma and comparisons",
        value,
        total,
        0.7,
        assumptions=["the bright lamp and slit regions are the presumed sources for the warm reflected streaks"],
        limitations=[
            "lamp cores are heavily output-clipped, so their measured chroma is biased toward encoded white",
            "the brightest part of the wet reflection is also near encoded white, which biases its chroma toward neutral even if the unclipped reflection is warmer",
            "wall and cobble albedo, geometry and roughness differ; this is a colour-direction comparison, not a reflectance measurement",
        ],
    )


def _streak_profile_measurement(annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    regs = [r for r in annotation["regions"] if "streak_strip" in _roles(r)]
    if not regs:
        return None
    regs = sorted(regs, key=lambda r: int(r["attributes"]["strip_index"]))
    entries = []
    center_mean = center_p95 = None
    for reg in regs:
        rid = reg["id"]
        idx = int(reg["attributes"]["strip_index"])
        mask = masks[rid]
        ls = luminance_summary(lum, mask)
        if idx == 0:
            center_mean = ls["mean"]
            center_p95 = ls["p95"]
        entries.append({
            "strip_index": idx,
            "region_id": rid,
            "mean": float(ls["mean"]),
            "median": float(ls["median"]),
            "p75": float(ls["p75"]),
            "p95": float(ls["p95"]),
            "sample_count": int(mask.sum()),
        })
    if center_mean is None:
        center_mean = entries[0]["mean"]
        center_p95 = entries[0]["p95"]
    for entry in entries:
        entry["mean_over_center"] = float(entry["mean"] / max(center_mean, 1e-12))
        entry["p95_over_center"] = float(entry["p95"] / max(center_p95, 1e-12))
    ids = [r["id"] for r in regs]
    return measurement(
        "wet_specular_streak_crossfall",
        "How does wet-streak luminance fall perpendicular to the streak axis by ordinal strip index?",
        "specular_streak_profile",
        ids,
        "Mean, median, p75 and p95 relative luminance are measured in thin annotated strips drawn parallel to the local streak axis. Strip index is signed ordinal offset perpendicular to that axis; no physical width or distance is assigned.",
        "relative luminance for strip statistics; dimensionless ratios for normalized entries",
        {"strips_sorted_by_ordinal_index": entries},
        int(sum(e["sample_count"] for e in entries)),
        0.68,
        assumptions=["the annotated strips follow the approximately straight local section of the streak"],
        limitations=[
            "the real streak is curved and perspective-distorted, so the parallel strips are a local ordinal cross-section rather than a physical width profile",
            "cobble texture and dark seams contribute variance inside every strip",
        ],
    )


def _bloom_profile_measurement(img_u8, annotation, ctx):
    lum, masks = ctx["lum"], ctx["masks"]
    regs = [r for r in annotation["regions"] if "bloom_ring" in _roles(r)]
    if len(regs) < 2:
        return None
    regs = sorted(regs, key=lambda r: int(r["attributes"]["bloom_index"]))
    entries = []
    for reg in regs:
        idx = int(reg["attributes"]["bloom_index"])
        rid = reg["id"]
        mask = masks[rid]
        ls = luminance_summary(lum, mask)
        entry = {
            "bloom_index": idx,
            "region_id": rid,
            "mean": float(ls["mean"]),
            "median": float(ls["median"]),
            "p75": float(ls["p75"]),
            "p95": float(ls["p95"]),
            "sample_count": int(mask.sum()),
        }
        if idx == 0:
            entry["clipping"] = _clip_stats(img_u8, lum, mask)
        entries.append(entry)
    by_index = {e["bloom_index"]: e for e in entries}
    comparisons = {}
    if 1 in by_index and 2 in by_index:
        comparisons["inner_mean_over_outer_mean"] = float(by_index[1]["mean"] / max(by_index[2]["mean"], 1e-12))
        comparisons["inner_median_over_outer_median"] = float(by_index[1]["median"] / max(by_index[2]["median"], 1e-12))
        comparisons["inner_p95_over_outer_p95"] = float(by_index[1]["p95"] / max(by_index[2]["p95"], 1e-12))
    ids = [r["id"] for r in regs]
    return measurement(
        "lamp_bloom_ring_profile",
        "Is there bloom evidence in a thin ring just outside the bright lamp core compared with farther out?",
        "bloom_profile",
        ids,
        "Mean and percentile relative luminance are measured in the annotated lamp core, the immediately surrounding annulus and a farther annular sector. Bloom-index ordinals order the samples outward but carry no physical radius.",
        "relative luminance for ring statistics; dimensionless ratios for comparisons and clipping fractions",
        {"rings_sorted_by_bloom_index": entries, "comparisons": comparisons},
        int(sum(e["sample_count"] for e in entries)),
        0.66,
        assumptions=["the annular polygons exclude the regions they enclose as annotated"],
        limitations=[
            "the farther annulus also contains wall, sky and fixture light even after the overlapping neighbouring-lamp sector is excluded, so it is a local background control rather than a clean point-spread measurement",
            "bloom index is ordinal only; no physical radius is inferred",
        ],
    )


def _realness_elements(stem):
    if stem == "forest-floor-mushrooms-and-moss":
        return [
            "deep cavities beneath the caps and log are structured and coloured rather than uniform black, with pale roots cutting across them",
            "mushroom caps carry broad soft lit planes while stems, gills and undersides fall into warm dark shade",
            "moss, leaf litter, bark and exposed roots hold dense high-frequency colour and luminance variation at several scales",
            "the background foliage is defocused into soft bokeh, separating it from the sharp forest-floor macro detail",
            "background fern-like fronds and branches layer soft silhouettes over the floor even where no clear same-class backlit pair is visible",
        ]
    if stem == "forest-sunbeams-and-fern-understory":
        return [
            "visible sunbeams are carved into separate shafts by canopy gaps, trunks and branches rather than forming a uniform glow",
            "fern fronds glow yellow-green against shaded fronds of the same class, giving strong foliage translucency",
            "the deep understory remains green and brown in shadow rather than neutral black",
            "overlapping fronds, stems and branches create fine occluding silhouettes at many spatial scales",
            "a small intense sun aperture coexists with broader compressed highlights on leaves and illuminated haze",
        ]
    if stem == "wet-stone-alley-at-night":
        return [
            "wet cobblestones stretch lamp reflections toward the viewer while stone seams and grain break them into dense glints",
            "the foreground puddle holds dark uninterrupted water beside distorted bright reflections of the facade",
            "small lamp cores are intensely clipped with warm bloom and radial streaks, while nearby wall illumination falls off smoothly",
            "door recesses and shaded stone remain warm brown rather than neutral black",
            "cobble seams, surface wear, sparse debris and planter edges give the foreground close-range macro structure",
            "a narrow cool window or doorway slit contrasts with the dominant warm lamp colour",
        ]
    return []


def analyze(img_u8, annotation, meta):
    """Measure one annotated group-5 reference photograph."""
    ctx = prepare(img_u8, annotation)
    # The colour-detail measurement needs the encoded input as well as the
    # prepared luminance/masks.  Keeping it in the context avoids a second copy
    # of the image anywhere else.
    ctx["img_u8"] = img_u8
    out = []
    stem = os.path.splitext(os.path.basename(annotation.get("image", {}).get("file", "")))[0]

    for maker in (
        lambda: _shadow_colour_measurement(img_u8, annotation, ctx),
        lambda: _highlight_measurement(img_u8, annotation, ctx),
        lambda: _detail_measurement(annotation, ctx),
        lambda: _foliage_translucency_measurement(img_u8, annotation, ctx),
        lambda: _macro_colour_detail_measurement(annotation, ctx),
        lambda: _alley_reflection_measurement(img_u8, annotation, ctx),
        lambda: _streak_profile_measurement(annotation, ctx),
        lambda: _bloom_profile_measurement(img_u8, annotation, ctx),
    ):
        result = maker()
        if result is not None:
            out.append(result)

    if stem == "forest-floor-mushrooms-and-moss" and not any(m.get("id") == "backlit_vs_shaded_foliage_ratio" for m in out):
        out.append(
            unavailable(
                "backlit_vs_shaded_foliage_ratio",
                "How much brighter is backlit or translucent foliage than shaded foliage of the same class?",
                "No clearly paired backlit and shaded foliage regions of the same class are visible in this shallow-focus forest-floor photograph; the translucent-looking mushroom caps are not foliage and are not substituted for them.",
                regions=[],
                kind="luminance_ratio",
            )
        )

    out.append(
        unavailable(
            "absolute_scene_light_levels",
            "What absolute scene luminance or lamp intensity produced this photograph?",
            "The PNG is display-referred 8-bit output with no exposure, calibration or optical metadata; only relative encoded colour and luminance ratios are supported.",
            regions=[],
            kind="physical_light_level",
        )
    )

    return {"measurements": out, "realness_elements": _realness_elements(stem)}
