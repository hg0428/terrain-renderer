"""Group 1 measurements: ridge aerial perspective, snow light, and sky gradients.

The module is annotation-driven. Ridge ordering is strictly ordinal (1 = nearest);
nothing here converts image position or haze into physical distance, altitude,
light level, extinction, or material albedo.
"""

import numpy as np

from ..api import SRGB_NOTE, measurement, prepare, unavailable
from ..color import linearize_srgb
from ..stats import chroma_ratio, detail_at_scales, luminance_summary, vertical_gradient

_LUM_UNITS = "relative luminance (dimensionless, 1.0 = encoded white)"
_RATIO_UNITS = "dimensionless ratio of relative luminance"
_DEPTH_LIMIT = "ridge depth_order is ordinal only; equal increments are not physical distances or even equal distance ratios"
_SURFACE_LIMIT = "broad ridge regions mix snow, rock, forest, sun and shadow, so the profile is an image-space aerial-perspective measurement, not isolated atmospheric extinction"


def _regs_with_label(annotation, label):
    return [r for r in annotation["regions"] if r.get("label") == label]


def _union_mask(shape, masks, ids):
    out = np.zeros(shape, dtype=bool)
    for rid in ids:
        out |= masks[rid]
    return out


def _summary_subset(summary):
    return {
        "mean": summary["mean"],
        "median": summary["median"],
        "min": summary["min"],
        "p5": summary["p5"],
        "p25": summary["p25"],
        "p75": summary["p75"],
        "p95": summary["p95"],
        "max": summary["max"],
        "std": summary["std"],
        "sample_count": summary["sample_count"],
    }


def _chroma_subset(chroma):
    return {
        "mean_rgb_linear": chroma["mean_rgb"],
        "blue_over_red": chroma["blue_over_red"],
        "green_over_red": chroma["green_over_red"],
        "sample_count": chroma["sample_count"],
    }


def _contrast_entry(front_depth, front, backing_label, backing):
    f = front["mean"]
    b = backing["mean"]
    hi = max(f, b)
    lo = min(f, b)
    michelson = (hi - lo) / max(hi + lo, 1e-12)
    return {
        "front_depth_order": front_depth,
        "backing": backing_label,
        "front_mean_luminance": f,
        "backing_mean_luminance": b,
        "front_over_back_mean_ratio": f / max(b, 1e-12),
        "signed_weber_front_minus_back_over_back": (f - b) / max(b, 1e-12),
        "michelson_contrast_magnitude": michelson,
    }


def _least_squares(xs, ys):
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    a = np.vstack([x, np.ones_like(x)]).T
    slope, intercept = np.linalg.lstsq(a, y, rcond=None)[0]
    return float(slope), float(intercept)


def _sky_row_bands(mask):
    rows = np.where(mask.any(axis=1))[0]
    if rows.size < 4:
        raise ValueError("fewer than four occupied sky rows")
    y0, y1 = int(rows[0]), int(rows[-1])
    span = y1 - y0 + 1
    band_h = max(2, int(round(span * 0.2)))
    yy = np.arange(mask.shape[0], dtype=np.int32)[:, None]
    top = mask & (yy >= y0) & (yy < y0 + band_h)
    horizon = mask & (yy <= y1) & (yy > y1 - band_h)
    return top, horizon, {"first_row": y0, "last_row": y1, "band_height_rows": band_h, "occupied_row_span": span}


def _finite_detail(detail):
    rms = {}
    counts = {}
    for key, value in detail["rms_by_scale"].items():
        count = detail["sample_count_by_scale"][key]
        if count > 0 and np.isfinite(value):
            rms[key] = value
            counts[key] = count
    return {"rms_by_scale": rms, "sample_count_by_scale": counts}


def _fisher_rock_snow_cover(lin, parent_mask, rock_mask, snow_mask):
    """Binary Fisher cover estimate inside a parent mask.

    This is deliberately simple and reproducible: the two annotated reference
    classes train one linear discriminant in linearized RGB; every parent pixel
    is then assigned to the nearer side of the Fisher midpoint. It is a cover
    estimate of display colour classes, never a physical albedo or material
    measurement.
    """
    xr = lin[rock_mask]
    xs = lin[snow_mask]
    if len(xr) < 8 or len(xs) < 8 or int(parent_mask.sum()) < 8:
        raise ValueError("not enough rock, snow or parent samples")
    mu_r = xr.mean(axis=0)
    mu_s = xs.mean(axis=0)
    cov_r = np.cov(xr, rowvar=False) * max(len(xr) - 1, 1)
    cov_s = np.cov(xs, rowvar=False) * max(len(xs) - 1, 1)
    pooled = (cov_r + cov_s) / max(len(xr) + len(xs) - 2, 1)
    pooled = pooled + np.eye(3) * 1e-9
    direction = np.linalg.solve(pooled, mu_s - mu_r)
    threshold = float(0.5 * (mu_s + mu_r) @ direction)
    xp = lin[parent_mask]
    scores = xp @ direction
    snow = scores > threshold
    score_std = float(scores.std())
    margin_width = 0.1 * max(score_std, 1e-12)
    low_margin = np.abs(scores - threshold) < margin_width
    return {
        "snow_cover_fraction": float(snow.mean()),
        "rock_cover_fraction": float((~snow).mean()),
        "low_discriminant_margin_fraction": float(low_margin.mean()),
        "fisher_direction_rgb": [float(v) for v in direction],
        "fisher_threshold": threshold,
        "parent_sample_count": int(parent_mask.sum()),
        "rock_reference_count": int(len(xr)),
        "snow_reference_count": int(len(xs)),
    }


def analyze(img_u8, annotation, meta):
    ctx = prepare(img_u8, annotation)
    lum, masks, shape = ctx["lum"], ctx["masks"], ctx["shape"]
    lin = linearize_srgb(img_u8[:, :, :3])
    out = []
    realness = []

    regions_by_id = {r["id"]: r for r in annotation["regions"]}
    sky_regs = _regs_with_label(annotation, "sky")
    sky_reg = sky_regs[0] if sky_regs else None
    ridge_regs = sorted(
        [r for r in _regs_with_label(annotation, "ridge_line") if r.get("depth_order") is not None],
        key=lambda r: r["depth_order"],
    )

    # ---- Ordinal ridge depth profile: luminance, chroma and contrast. ----
    ridge_entries = []
    if len(ridge_regs) >= 2:
        chroma_entries = []
        total_count = 0
        for reg in ridge_regs:
            rid = reg["id"]
            mask = masks[rid]
            summary = luminance_summary(lum, mask)
            chroma = chroma_ratio(img_u8, mask)
            ridge_entries.append(
                {
                    "depth_order": reg["depth_order"],
                    "region_id": rid,
                    "mean": summary["mean"],
                    "median": summary["median"],
                    "p5": summary["p5"],
                    "p95": summary["p95"],
                    "std": summary["std"],
                    "sample_count": summary["sample_count"],
                    "annotator_confidence": reg["confidence"],
                }
            )
            chroma_entries.append(
                {
                    "depth_order": reg["depth_order"],
                    "region_id": rid,
                    "mean_rgb_linear": chroma["mean_rgb"],
                    "blue_over_red": chroma["blue_over_red"],
                    "green_over_red": chroma["green_over_red"],
                    "sample_count": chroma["sample_count"],
                    "annotator_confidence": reg["confidence"],
                }
            )
            total_count += summary["sample_count"]

        ridge_ids = [r["id"] for r in ridge_regs]
        confidence = float(np.median([r["confidence"] for r in ridge_regs]) * 0.9)
        out.append(
            measurement(
                "ridge_depth_luminance_profile",
                "How does mean relative luminance change with ordinal ridge depth order?",
                "aerial_perspective_profile",
                ridge_ids,
                "Exact sRGB-linearized luminance is averaged and percentiled independently inside each annotated ridge_line region. Depth order comes only from the ordinal annotation.",
                _LUM_UNITS,
                {"by_depth_order": ridge_entries},
                total_count,
                confidence,
                assumptions=[SRGB_NOTE, "each polygon is a representative interior sample of its labelled ridge layer"],
                limitations=[_DEPTH_LIMIT, _SURFACE_LIMIT],
            )
        )
        out.append(
            measurement(
                "ridge_depth_colour_direction",
                "How does linear-light blue/red colour direction shift with ordinal ridge depth order?",
                "colour_direction_profile",
                ridge_ids,
                "Mean linearized R, G and B are computed inside each ridge region; colour direction is reported as blue/red and green/red ratios of those means.",
                "dimensionless linear-light channel ratios; mean_rgb entries are linear channel values in [0, 1]",
                {"by_depth_order": chroma_entries},
                total_count,
                confidence,
                assumptions=[SRGB_NOTE, "channel ratios describe display colour direction, not material spectra"],
                limitations=[_DEPTH_LIMIT, "white snow, forest colour, cloud haze and local illumination all affect the ratios in addition to aerial perspective", "blue/red and green/red ratios become sensitive in near-black regions because the red denominator is small"],
            )
        )

        pairs = []
        for i in range(len(ridge_entries) - 1):
            front = ridge_entries[i]
            back = ridge_entries[i + 1]
            pairs.append(
                _contrast_entry(
                    front["depth_order"],
                    front,
                    f"ridge_depth{back['depth_order']}",
                    back,
                )
            )
        ridge_union = _union_mask(shape, masks, ridge_ids)
        unique_count = int(ridge_union.sum())
        if sky_reg is not None:
            sky_mask = masks[sky_reg["id"]]
            whole_sky_summary = luminance_summary(lum, sky_mask)
            farthest = ridge_entries[-1]
            try:
                _, horizon_sky_mask, _ = _sky_row_bands(sky_mask)
                horizon_sky_summary = luminance_summary(lum, horizon_sky_mask)
            except ValueError:
                horizon_sky_summary = whole_sky_summary
            sky_pair = _contrast_entry(
                farthest["depth_order"],
                farthest,
                "horizon_sky",
                {"mean": horizon_sky_summary["mean"]},
            )
            sky_pair["whole_sky_mean_luminance"] = whole_sky_summary["mean"]
            sky_pair["horizon_sky_sample_count"] = horizon_sky_summary["sample_count"]
            pairs.append(sky_pair)
            unique_count = int((ridge_union | sky_mask).sum())

        fit = None
        if len(pairs) >= 2:
            slope, intercept = _least_squares(
                [p["front_depth_order"] for p in pairs],
                [p["michelson_contrast_magnitude"] for p in pairs],
            )
            first = pairs[0]["michelson_contrast_magnitude"]
            last = pairs[-1]["michelson_contrast_magnitude"]
            fit = {
                "michelson_slope_per_ordinal_depth_step": slope,
                "michelson_intercept": intercept,
                "nearest_pair_contrast": first,
                "farthest_pair_contrast": last,
                "farthest_over_nearest_contrast_ratio": last / max(first, 1e-12),
                "monotonic_nonincreasing_by_ordinal_step": all(
                    pairs[i + 1]["michelson_contrast_magnitude"] <= pairs[i]["michelson_contrast_magnitude"]
                    for i in range(len(pairs) - 1)
                ),
            }
        out.append(
            measurement(
                "ridge_contrast_falloff_by_depth_order",
                "How does luminance contrast against the ridge behind, or against sky for the farthest ridge, fall with ordinal depth order?",
                "contrast_falloff",
                ridge_ids + ([sky_reg["id"]] if sky_reg is not None else []),
                "Adjacent ordinal ridge means are compared. For the farthest annotated ridge the backing region is the lower 20 percent occupied-row band of the annotated sky, because that is the sky local to the skyline; the whole-sky mean is also recorded on that pair. Michelson magnitude is (max-min)/(max+min) of the two mean luminances; the ordinal fit is descriptive only.",
                "dimensionless Michelson luminance contrast and luminance ratios",
                {"pairs": pairs, "ordinal_trend": fit},
                unique_count,
                confidence * 0.9,
                assumptions=[SRGB_NOTE, "the next higher depth_order is treated as the backing ridge even where the terrain weaves laterally"],
                limitations=[_DEPTH_LIMIT, "region-mean contrast is not a boundary-local contrast and is affected by surface albedo, illumination direction and annotation overlap"],
            )
        )
    else:
        out.append(
            unavailable(
                "ridge_depth_luminance_profile",
                "How does mean relative luminance change with ordinal ridge depth order?",
                "fewer than two annotated ridge_line regions with depth_order exist",
                regions=[r["id"] for r in ridge_regs],
                kind="aerial_perspective_profile",
            )
        )

    # ---- Sky gradient and upper-to-horizon colour direction. ----
    if sky_reg is not None:
        sky_id = sky_reg["id"]
        sky_mask = masks[sky_id]
        cloud_note = str(sky_reg.get("attributes", {}).get("cloud_cover", ""))
        contamination = str(sky_reg.get("attributes", {}).get("contamination", ""))
        sky_limits = ["the lower edge is interrupted by terrain, so rows near the horizon have shorter horizontal support"]
        if cloud_note:
            sky_limits.append(f"annotated sky cloud cover: {cloud_note}")
        if contamination:
            sky_limits.append(f"annotated sky contamination: {contamination}")
        visible_gradient = None
        visible_gradient_error = None
        try:
            gradient = vertical_gradient(lum, sky_mask)
            visible_gradient = gradient
            out.append(
                measurement(
                    "sky_vertical_luminance_gradient",
                    "How does sky luminance change vertically from the top of the frame toward the horizon?",
                    "vertical_gradient",
                    [sky_id],
                    "For each image row with at least eight sky samples, row-median relative luminance is fitted by least squares against normalized image row position (0 top, 1 bottom).",
                    "relative luminance per full image height",
                    gradient,
                    gradient["sample_count"],
                    sky_reg["confidence"] * 0.88,
                    assumptions=[SRGB_NOTE, "the annotated polygon contains sky as labelled"],
                    limitations=sky_limits,
                )
            )
        except ValueError as exc:
            visible_gradient_error = str(exc)
            out.append(
                unavailable(
                    "sky_vertical_luminance_gradient",
                    "How does sky luminance change vertically from the top of the frame toward the horizon?",
                    str(exc),
                    regions=[sky_id],
                    kind="vertical_gradient",
                )
            )
        try:
            top_mask, horizon_mask, band_info = _sky_row_bands(sky_mask)
            top_lum = luminance_summary(lum, top_mask)
            hor_lum = luminance_summary(lum, horizon_mask)
            top_chroma = chroma_ratio(img_u8, top_mask)
            hor_chroma = chroma_ratio(img_u8, horizon_mask)
            out.append(
                measurement(
                    "sky_top_to_horizon_colour_direction",
                    "How do luminance and blue/red colour direction differ between the upper sky and the horizon sky?",
                    "sky_colour_gradient",
                    [sky_id],
                    "The top and bottom 20 percent of the occupied row span of the annotated sky mask are compared. Means are exact sRGB-linearized values; horizon means the lower sky band in frame, not a physical horizon.",
                    "relative luminance and dimensionless linear-light channel ratios",
                    {
                        "row_bands": band_info,
                        "upper_sky": {"mean_luminance": top_lum["mean"], "median_luminance": top_lum["median"], "blue_over_red": top_chroma["blue_over_red"], "green_over_red": top_chroma["green_over_red"], "mean_rgb_linear": top_chroma["mean_rgb"], "sample_count": top_lum["sample_count"]},
                        "horizon_sky": {"mean_luminance": hor_lum["mean"], "median_luminance": hor_lum["median"], "blue_over_red": hor_chroma["blue_over_red"], "green_over_red": hor_chroma["green_over_red"], "mean_rgb_linear": hor_chroma["mean_rgb"], "sample_count": hor_lum["sample_count"]},
                        "horizon_over_upper_mean_luminance_ratio": hor_lum["mean"] / max(top_lum["mean"], 1e-12),
                        "horizon_minus_upper_blue_over_red": hor_chroma["blue_over_red"] - top_chroma["blue_over_red"],
                    },
                    top_lum["sample_count"] + hor_lum["sample_count"],
                    sky_reg["confidence"] * 0.84,
                    assumptions=[SRGB_NOTE, "the compared row bands are subsets of the same annotated sky region"],
                    limitations=sky_limits,
                )
            )
        except ValueError as exc:
            out.append(
                unavailable(
                    "sky_top_to_horizon_colour_direction",
                    "How do luminance and blue/red colour direction differ between the upper sky and the horizon sky?",
                    str(exc),
                    regions=[sky_id],
                    kind="sky_colour_gradient",
                )
            )
        cloud_note_l = cloud_note.lower()
        if "heavy" in cloud_note_l:
            out.append(
                unavailable(
                    "cloud_free_sky_vertical_gradient",
                    "What is the vertical gradient of completely cloud-free sky in this photograph?",
                    "the visible sky is filled or crossed by cloud almost everywhere, so no contiguous cloud-free vertical window wide enough for a defensible row-wise gradient exists",
                    regions=[sky_id],
                    kind="vertical_gradient",
                )
            )
        elif "clear" in cloud_note_l:
            if visible_gradient is not None:
                out.append(
                    measurement(
                        "cloud_free_sky_vertical_gradient",
                        "What is the vertical gradient of completely cloud-free sky in this photograph?",
                        "vertical_gradient",
                        [sky_id],
                        "The annotated sky is essentially cloud-free, so the visible-sky mask is itself the cloud-free subset available in this image. Row-median relative luminance is fitted by least squares against normalized image row position; the annotated contrail exclusion is retained.",
                        "relative luminance per full image height",
                        visible_gradient,
                        visible_gradient["sample_count"],
                        sky_reg["confidence"] * 0.9,
                        assumptions=[SRGB_NOTE, "the annotated sky is cloud-free apart from explicitly excluded thin contrails"],
                        limitations=sky_limits,
                    )
                )
            else:
                out.append(
                    unavailable(
                        "cloud_free_sky_vertical_gradient",
                        "What is the vertical gradient of completely cloud-free sky in this photograph?",
                        visible_gradient_error or "not enough sky rows for a gradient",
                        regions=[sky_id],
                        kind="vertical_gradient",
                    )
                )
        else:
            out.append(
                unavailable(
                    "cloud_free_sky_vertical_gradient",
                    "What is the vertical gradient of completely cloud-free sky in this photograph?",
                    "the annotation does not identify a contiguous cloud-free sky region separately from cloud",
                    regions=[sky_id],
                    kind="vertical_gradient",
                )
            )

    # ---- Sunlit versus shadowed snow. ----
    sun_regs = _regs_with_label(annotation, "snow_sunlit")
    shadow_regs = _regs_with_label(annotation, "snow_shadowed")
    if sun_regs and shadow_regs:
        sun_ids = [r["id"] for r in sun_regs]
        shadow_ids = [r["id"] for r in shadow_regs]
        sun_mask = _union_mask(shape, masks, sun_ids)
        shadow_mask = _union_mask(shape, masks, shadow_ids)
        sun_sum = luminance_summary(lum, sun_mask)
        shadow_sum = luminance_summary(lum, shadow_mask)
        per_sun = {r["id"]: _summary_subset(luminance_summary(lum, masks[r["id"]])) for r in sun_regs}
        per_shadow = {r["id"]: _summary_subset(luminance_summary(lum, masks[r["id"]])) for r in shadow_regs}
        snow_conf = min([r["confidence"] for r in sun_regs + shadow_regs]) * 0.95
        out.append(
            measurement(
                "sunlit_to_shadowed_snow_luminance_ratio",
                "How much brighter is sunlit snow than shadowed snow, and does either distribution hit white or black?",
                "snow_luminance_distribution",
                sun_ids + shadow_ids,
                "All annotated sunlit snow pixels are pooled separately from all annotated shadowed snow pixels. Means, medians, minima, maxima and percentiles use exact sRGB-linearized relative luminance.",
                "dimensionless luminance ratio; nested distributions are relative luminance",
                {
                    "sunlit_pooled": _summary_subset(sun_sum),
                    "shadowed_pooled": _summary_subset(shadow_sum),
                    "mean_sunlit_over_shadowed": sun_sum["mean"] / max(shadow_sum["mean"], 1e-12),
                    "median_sunlit_over_shadowed": sun_sum["median"] / max(shadow_sum["median"], 1e-12),
                    "sunlit_regions": per_sun,
                    "shadowed_regions": per_shadow,
                },
                int(sun_mask.sum()) + int(shadow_mask.sum()),
                snow_conf,
                assumptions=[SRGB_NOTE, "annotated snow areas represent snow surface despite tracks and small debris"],
                limitations=["display white clipping may compress the sunlit upper tail", "a few non-snow pixels may remain in rough snow; exclusions remove only conspicuous objects"],
            )
        )

        sun_chroma = chroma_ratio(img_u8, sun_mask)
        shadow_chroma = chroma_ratio(img_u8, shadow_mask)
        out.append(
            measurement(
                "sunlit_shadowed_snow_colour_direction",
                "Is shadowed snow clearly blue relative to sunlit snow in linear light?",
                "snow_colour_direction",
                sun_ids + shadow_ids,
                "Mean linearized RGB is pooled over all sunlit and shadowed snow annotations. Colour direction is reported as blue/red and green/red ratios of the means.",
                "dimensionless linear-light channel ratios",
                {
                    "sunlit": _chroma_subset(sun_chroma),
                    "shadowed": _chroma_subset(shadow_chroma),
                    "shadowed_blue_over_red_divided_by_sunlit": shadow_chroma["blue_over_red"] / max(sun_chroma["blue_over_red"], 1e-12),
                    "shadowed_minus_sunlit_blue_over_red": shadow_chroma["blue_over_red"] - sun_chroma["blue_over_red"],
                },
                int(sun_mask.sum()) + int(shadow_mask.sum()),
                snow_conf,
                assumptions=[SRGB_NOTE, "colour direction is a ratio in display linear light, not a physical illumination spectrum"],
                limitations=["local posture, exposure and white balance affect absolute chroma; only within-image direction is meaningful"],
            )
        )

        detail_sun = _finite_detail(detail_at_scales(lum, sun_mask))
        detail_shadow = _finite_detail(detail_at_scales(lum, shadow_mask))
        if detail_sun["rms_by_scale"] and detail_shadow["rms_by_scale"]:
            out.append(
                measurement(
                    "sunlit_shadowed_snow_detail_at_scales",
                    "Does nearly white sunlit snow retain surface detail, and how does that compare with shadowed snow?",
                    "detail_spectrum",
                    sun_ids + shadow_ids,
                    "Difference-of-boxes octave-band RMS is computed on relative luminance at scales 2, 4, 8, 16 and 32 px, using only anchors whose full 2s support lies inside the pooled masks.",
                    "relative luminance RMS per octave scale",
                    {"sunlit": detail_sun, "shadowed": detail_shadow, "scales_are_pixels": [2, 4, 8, 16, 32]},
                    int(sun_mask.sum()) + int(shadow_mask.sum()),
                    snow_conf * 0.9,
                    assumptions=[SRGB_NOTE, "track and wind texture inside the annotations is genuine snow-surface structure"],
                    limitations=["white clipping can suppress measured sunlit detail", "the pooled regions are disconnected; only fully supported windows contribute at each scale"],
                )
            )

    # ---- Snow-panorama valley fog bank and the ridge protruding through it. ----
    fog_regs = _regs_with_label(annotation, "valley_fog")
    emergent_regs = _regs_with_label(annotation, "fog_emergent_ridge")
    if fog_regs and emergent_regs:
        fog_mask = _union_mask(shape, masks, [r["id"] for r in fog_regs])
        ridge_mask = _union_mask(shape, masks, [r["id"] for r in emergent_regs])
        fog_sum = luminance_summary(lum, fog_mask)
        ridge_sum = luminance_summary(lum, ridge_mask)
        ids = [r["id"] for r in fog_regs + emergent_regs]
        out.append(
            measurement(
                "valley_fog_to_emergent_ridge_contrast",
                "How luminous is the flat valley fog bank against the ridge rising out of it?",
                "mist_layer_contrast",
                ids,
                "Mean and percentile relative luminance in the fog annotation are compared with the protruding rock-and-snow ridge annotation.",
                "dimensionless luminance ratio; nested summaries are relative luminance",
                {
                    "fog": _summary_subset(fog_sum),
                    "emergent_ridge": _summary_subset(ridge_sum),
                    "fog_over_ridge_mean_ratio": fog_sum["mean"] / max(ridge_sum["mean"], 1e-12),
                    "fog_minus_ridge_mean_luminance": fog_sum["mean"] - ridge_sum["mean"],
                },
                int(fog_mask.sum()) + int(ridge_mask.sum()),
                min(r["confidence"] for r in fog_regs + emergent_regs) * 0.9,
                assumptions=[SRGB_NOTE, "the fog annotation excludes the protruding peak as labelled"],
                limitations=["the fog bank is display brightness only; no extinction, density or physical depth can be inferred"],
            )
        )

    # ---- Valley mist in the forest images. ----
    mist_regs = _regs_with_label(annotation, "valley_mist")
    if mist_regs and ridge_regs:
        mist_ids = [r["id"] for r in mist_regs]
        mist_mask = _union_mask(shape, masks, mist_ids)
        mist_sum = luminance_summary(lum, mist_mask)
        mist_reference = next((r for r in ridge_regs if r.get("depth_order") == 3), ridge_regs[min(1, len(ridge_regs) - 1)])
        ref_sum = luminance_summary(lum, masks[mist_reference["id"]])
        out.append(
            measurement(
                "valley_mist_to_emerging_ridge_luminance_ratio",
                "How luminous are valley mist ribbons against the forested ridge layer rising through them?",
                "mist_layer_contrast",
                mist_ids + [mist_reference["id"]],
                "Pooled valley_mist annotations are compared with the depth_order-3 ridge_line annotation, which is the first distinct forested layer emerging through the mist in these annotations.",
                "dimensionless luminance ratio; nested summaries are relative luminance",
                {
                    "mist": _summary_subset(mist_sum),
                    "reference_ridge": {"region_id": mist_reference["id"], "depth_order": mist_reference["depth_order"], **_summary_subset(ref_sum)},
                    "mist_over_ridge_mean_ratio": mist_sum["mean"] / max(ref_sum["mean"], 1e-12),
                    "mist_minus_ridge_mean_luminance": mist_sum["mean"] - ref_sum["mean"],
                },
                int(mist_mask.sum()) + int(masks[mist_reference["id"]].sum()),
                min([r["confidence"] for r in mist_regs] + [mist_reference["confidence"]]) * 0.85,
                assumptions=[SRGB_NOTE, "annotated bright ribbons are mist rather than cloud sky or bare bright ground"],
                limitations=["tree islands remain inside some mist polygons and lower the mean", "no fog density or depth is inferable"],
            )
        )

    # ---- Rock-versus-snow on the near mountainside. ----
    parent_regs = _regs_with_label(annotation, "mountainside")
    rock_regs = _regs_with_label(annotation, "rock_exposed")
    snow_ref_regs = _regs_with_label(annotation, "snow_on_mountainside")
    if parent_regs and rock_regs and snow_ref_regs:
        parent = parent_regs[0]
        parent_mask = masks[parent["id"]]
        rock_ids = [r["id"] for r in rock_regs]
        snow_ids = [r["id"] for r in snow_ref_regs]
        rock_mask = _union_mask(shape, masks, rock_ids)
        snow_mask = _union_mask(shape, masks, snow_ids)
        ids = [parent["id"]] + rock_ids + snow_ids
        try:
            cover = _fisher_rock_snow_cover(lin, parent_mask, rock_mask, snow_mask)
            rock_sum = luminance_summary(lum, rock_mask)
            snow_sum = luminance_summary(lum, snow_mask)
            rock_chroma = chroma_ratio(img_u8, rock_mask)
            snow_chroma = chroma_ratio(img_u8, snow_mask)
            out.append(
                measurement(
                    "near_mountainside_rock_snow_cover_and_luminance",
                    "Within the near mountainside, how much reads as steep exposed rock versus snow, and how do their luminances differ?",
                    "surface_cover_estimate",
                    ids,
                    "Annotated exposed-rock and snow reference pixels train a binary Fisher linear discriminant in exact linearized sRGB RGB. Every pixel inside the parent mountainside is assigned to snow or rock at the Fisher midpoint; fractions are pixel-count fractions of the parent mask.",
                    "dimensionless cover fraction; nested luminance summaries are relative luminance and channel ratios are dimensionless",
                    {
                        "cover": cover,
                        "rock_reference": {"luminance": _summary_subset(rock_sum), "chroma": _chroma_subset(rock_chroma)},
                        "snow_reference": {"luminance": _summary_subset(snow_sum), "chroma": _chroma_subset(snow_chroma)},
                        "snow_reference_mean_over_rock": snow_sum["mean"] / max(rock_sum["mean"], 1e-12),
                    },
                    int(parent_mask.sum()) + int(rock_mask.sum()) + int(snow_mask.sum()),
                    min([parent["confidence"]] + [r["confidence"] for r in rock_regs + snow_ref_regs]) * 0.72,
                    assumptions=[SRGB_NOTE, "the parent mountainside contains essentially only rock, snow and their mixed pixels", "reference polygons are representative of the two display-colour classes"],
                    limitations=["binary assignment forces shaded snow, rock shadow and mixed pixels into one class", "this is a display-colour cover estimate, not geological cover or albedo", "class overlap is reported only through the low-margin fraction"],
                )
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            out.append(
                unavailable(
                    "near_mountainside_rock_snow_cover_and_luminance",
                    "Within the near mountainside, how much reads as steep exposed rock versus snow, and how do their luminances differ?",
                    str(exc),
                    regions=ids,
                    kind="surface_cover_estimate",
                )
            )

    # ---- Luminance step across a far skyline edge. ----
    edge_sky = _regs_with_label(annotation, "edge_sky_strip")
    edge_ridge = _regs_with_label(annotation, "edge_ridge_strip")
    if edge_sky and edge_ridge:
        sky_strip = edge_sky[0]
        ridge_strip = edge_ridge[0]
        sm = masks[sky_strip["id"]]
        rm = masks[ridge_strip["id"]]
        ss = luminance_summary(lum, sm)
        rs = luminance_summary(lum, rm)
        step = rs["mean"] - ss["mean"]
        out.append(
            measurement(
                "far_ridge_edge_luminance_step",
                "How large is the luminance step across the thin sky/ridge strips at a far skyline edge?",
                "edge_step",
                [sky_strip["id"], ridge_strip["id"]],
                "Two approximately six-pixel-wide annotations parallel to the same skyline are compared. The reported step is ridge-strip mean minus sky-strip mean in exact sRGB-linearized relative luminance.",
                "relative luminance step; ratios dimensionless",
                {
                    "sky_strip": _summary_subset(ss),
                    "ridge_strip": _summary_subset(rs),
                    "ridge_minus_sky_mean_step": step,
                    "absolute_mean_step": abs(step),
                    "ridge_over_sky_mean_ratio": rs["mean"] / max(ss["mean"], 1e-12),
                    "nominal_strip_width_px": ridge_strip.get("attributes", {}).get("nominal_strip_width_px"),
                },
                int(sm.sum()) + int(rm.sum()),
                min(sky_strip["confidence"], ridge_strip["confidence"]) * 0.8,
                assumptions=[SRGB_NOTE, "the two polygons follow opposite sides of the same silhouette as annotated"],
                limitations=["the strips measure local display contrast, not optical MTF or physical edge width", "the absolute farthest peaks merge with haze; this is the selected crisp far skyline segment, with the depth ordinal recorded on the annotation"],
            )
        )

    # ---- Explicitly unsupported physical interpretation. ----
    out.append(
        unavailable(
            "physical_atmospheric_extinction_or_distance",
            "What physical atmospheric extinction or metric ridge distances do these photographs imply?",
            "single display-referred 8-bit photographs carry neither calibrated scene radiance nor metric depth; ridge ordering is ordinal and contrast measurements remain image-space statistics",
            regions=[r["id"] for r in ridge_regs],
            kind="physical_inference",
        )
    )

    stem = annotation.get("image", {}).get("file", "")
    if "snow-covered-alpine" in stem:
        realness.extend(
            [
                "many ridge lines overlap to the horizon while their silhouettes remain crisp instead of dissolving into a flat haze band",
                "a flat-topped valley fog bank fills the low terrain while rocky peaks rise cleanly through it",
                "sunlit snow approaches encoded white yet retains ski tracks, footprints, wind texture and small shadows",
                "shadowed snow stays visibly blue and luminous rather than black, preserving surface undulations",
                "grey-brown rock appears where slopes are steep, in strata-like bands broken by snow on ledges",
                "long terrain shadows carve large blue shapes across otherwise continuous snowfields",
                "dark conifer texture and tiny valley-floor structures supply scale beneath the high snow slopes",
            ]
        )
    elif "autumn-forest-ridges-at-sunset" in stem:
        realness.extend(
            [
                "successive forest ridges compress into darker, lower-contrast silhouettes beneath a bright sunset horizon",
                "warm grazing sunlight catches ridge crests and individual treetops while adjacent forest hollows remain deep green and brown",
                "autumn colour is patchy at the scale of individual trees rather than a uniform orange material",
                "thin clouds form layered horizontal bands and carry the same warm horizon light as the sky",
                "the nearest canopy carries fine high-frequency tree texture that distant ridges lose progressively",
            ]
        )
    elif "misty-autumn-ridges" in stem:
        realness.extend(
            [
                "bright mist occupies the valleys in horizontally connected ribbons while forested ridge tops emerge as dark islands",
                "successive ridge layers are separated by cool blue haze even though the sky itself is warm orange",
                "the foreground canopy keeps individual-tree colour variation and deep shadow while distant forests merge into broad silhouettes",
                "the clouded orange sky has both bright horizon gaps and dark upper cloud masses, giving a strong warm-to-cool contrast with the valleys",
                "small patches of red, orange and yellow foliage survive in the near forest instead of the canopy reading as one flat green mass",
            ]
        )

    return {"measurements": out, "realness_elements": realness}
