"""Group 3 measurements: lake reflections, water colour, and visible bottoms.

The module is annotation-driven. Regions carry an ``attributes.measurement``
tag; the measurements here combine those regions without inferring physical
water depth, scene radiance, or reflectance constants. Edge widths are image
space widths in pixels. Depth orders are ordinal labels copied from the
annotation, never bathymetry.
"""

import math
import os

import numpy as np

from ..api import measurement, prepare, unavailable
from ..color import linearize_srgb
from ..stats import detail_at_scales, luminance_summary

LOGIT_10_TO_90 = 2.0 * math.log(9.0)


def _measurement_tag(region):
    return region.get("attributes", {}).get("measurement")


def _group_regions(annotation, measurement_name, key=None):
    """Group regions by pair/state/class while keeping the annotation ids."""
    grouped = {}
    for reg in annotation["regions"]:
        attrs = reg.get("attributes", {})
        if attrs.get("measurement") != measurement_name:
            continue
        if key is None:
            group = attrs.get("pair", "default")
        else:
            group = attrs.get(key, "default")
        grouped.setdefault(group, []).append(reg)
    return grouped


def _union_masks(masks, regs):
    out = None
    for reg in regs:
        m = masks[reg["id"]]
        out = m.copy() if out is None else (out | m)
    if out is None:
        raise ValueError("no regions in union")
    return out


def _colour_summary(img_u8, lut, lum, mask):
    """Luminance and linearized colour means inside one mask.

    The lookup table is the exact shared sRGB EOTF evaluated at the 256 possible
    8-bit inputs. Using it per masked pixel is identical to linearizing the full
    image but avoids another full-resolution floating-point copy of a large PNG.
    """
    base = luminance_summary(lum, mask)
    rgb = []
    for channel in range(3):
        vals = lut[img_u8[:, :, channel][mask]]
        rgb.append(float(vals.mean()))
    mean_channel = sum(rgb) / 3.0
    span = max(rgb) - min(rgb)
    return {
        "mean_luminance": float(base["mean"]),
        "median_luminance": float(base["median"]),
        "p5_luminance": float(base["p5"]),
        "p95_luminance": float(base["p95"]),
        "std_luminance": float(base["std"]),
        "mean_rgb_linear": [float(x) for x in rgb],
        "blue_over_red": float(rgb[2] / max(rgb[0], 1e-12)),
        "green_over_red": float(rgb[1] / max(rgb[0], 1e-12)),
        "rgb_span_saturation_proxy": float(span / max(mean_channel, 1e-12)),
        "sample_count": int(base["sample_count"]),
    }


def _profile(x, y, bin_width=1.0):
    """Mean y in contiguous 1 px projection bins, dropping sparse edge bins."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = math.floor(float(x.min()) / bin_width) * bin_width
    ib = np.floor((x - x0) / bin_width).astype(np.int64)
    nb = int(ib.max()) + 1
    counts = np.bincount(ib, minlength=nb).astype(np.float64)
    sums = np.bincount(ib, weights=y, minlength=nb)
    threshold = max(3.0, 0.15 * float(counts.max()))
    ids = np.where(counts >= threshold)[0]
    if ids.size == 0:
        raise ValueError("no populated profile bins")
    runs = []
    start = prev = int(ids[0])
    for z in ids[1:]:
        z = int(z)
        if z == prev + 1:
            prev = z
        else:
            runs.append((start, prev))
            start = prev = z
    runs.append((start, prev))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    idx = np.arange(a, b + 1)
    return x0 + (idx + 0.5) * bin_width, sums[idx] / counts[idx], counts[idx]


def _fit_logistic(x, y, w):
    """Weighted least-squares sigmoid fit; width is the 10–90% width in px.

    For fixed centre and scale the model is linear in offset and amplitude.
    Those two coefficients are solved exactly while centre and scale are grid
    searched. This is an edge-width estimator, not a physical blur kernel fit.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    span = float(x[-1] - x[0])
    if x.size < 8 or span < 6.0:
        raise ValueError("too few profile bins for a transition fit")
    centres = np.linspace(x[0] + 0.12 * span, x[-1] - 0.12 * span, max(25, int(span)))
    scales = np.geomspace(0.35, max(1.0, span / 3.5), 30)
    sw = float(w.sum())
    sy = float((w * y).sum())
    best = None
    for centre in centres:
        zbase = x - centre
        for scale in scales:
            sig = 1.0 / (1.0 + np.exp(-np.clip(zbase / scale, -40.0, 40.0)))
            sx = float((w * sig).sum())
            sxx = float((w * sig * sig).sum())
            sxy = float((w * sig * y).sum())
            det = sxx * sw - sx * sx
            if abs(det) < 1e-12:
                continue
            amp = (sxy * sw - sx * sy) / det
            off = (sxx * sy - sx * sxy) / det
            pred = amp * sig + off
            rss = float((w * (y - pred) ** 2).sum() / sw)
            if best is None or rss < best[0]:
                best = (rss, float(centre), float(scale), float(amp), float(off))
    if best is None:
        raise ValueError("sigmoid fit degenerated")
    rss, centre, scale, amp, off = best
    rmse = math.sqrt(rss)
    return {
        "width_px": float(LOGIT_10_TO_90 * scale),
        "centre_projection_px": float(centre),
        "sigmoid_scale_px": float(scale),
        "signed_amplitude_luminance": float(amp),
        "endpoint_luminance_low": float(min(off, off + amp)),
        "endpoint_luminance_high": float(max(off, off + amp)),
        "fit_rmse_luminance": float(rmse),
        "fit_rmse_over_amplitude": float(rmse / max(abs(amp), 1e-12)),
        "profile_bins": int(x.size),
    }


def _slice_midpoint(x, y):
    """Estimate the transition centre in one narrow along-edge slice.

    Endpoint plateaus are robust medians. The centre is the strongest-slope
    crossing of the normalized midpoint. This deliberately estimates only the
    centre; the final width is fit after all slices are aligned.
    """
    if x.size < 8:
        raise ValueError("too few slice bins")
    m = max(2, x.size // 7)
    low = float(np.median(y[:m]))
    high = float(np.median(y[-m:]))
    amp = high - low
    if abs(amp) < 0.055:
        raise ValueError("weak luminance step")
    smooth = np.convolve(y, np.ones(3) / 3.0, mode="same")
    z = (smooth - low) / amp
    lo = max(1, x.size // 8)
    hi = min(x.size - 2, x.size - lo)
    best = None
    for i in range(lo, hi):
        z0, z1 = float(z[i]), float(z[i + 1])
        if (z0 - 0.5) * (z1 - 0.5) > 0.0 or z0 == z1:
            continue
        slope = (z1 - z0) / float(x[i + 1] - x[i])
        score = abs(slope)
        if best is None or score > best[0]:
            best = (score, i, slope)
    if best is None or best[0] < 0.004:
        raise ValueError("no usable midpoint crossing")
    _score, i, _slope = best
    frac = (0.5 - float(z[i])) / (float(z[i + 1]) - float(z[i]))
    centre = float(x[i] + frac * (x[i + 1] - x[i]))
    return centre, float(amp)


def _fit_strip_transition(lum, mask, axis, slice_width_px=14.0):
    """Fit fixed-view and slice-aligned transition widths for an edge strip.

    The unaligned profile is the direct image-space average across the annotated
    strip. For the local estimate the strip is subdivided along the boundary,
    each slice's midpoint is estimated, profiles are re-centred, and one sigmoid
    is fit to the aligned aggregate. The residual centreline wander is reported
    separately so geometric ripple distortion is not silently called blur.
    """
    n = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("profile axis is malformed")
    n /= norm
    tangent = np.array([-n[1], n[0]], dtype=np.float64)
    ys, xs = np.nonzero(mask)
    if xs.size < 64:
        raise ValueError("strip has too few pixels")
    vals = lum[ys, xs].astype(np.float64)
    xc = xs.astype(np.float64) + 0.5
    yc = ys.astype(np.float64) + 0.5
    v = xc * n[0] + yc * n[1]
    u = xc * tangent[0] + yc * tangent[1]

    xp, yp, wp = _profile(v, vals)
    unaligned = _fit_logistic(xp, yp, wp)

    edges = np.arange(float(u.min()), float(u.max()) + slice_width_px, slice_width_px)
    centres = []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (u >= a) & (u < b)
        if int(sel.sum()) < 100:
            continue
        try:
            xsli, ysli, _wsli = _profile(v[sel], vals[sel])
            centre, amp = _slice_midpoint(xsli, ysli)
        except ValueError:
            continue
        centres.append((0.5 * (a + b), centre, amp))
    if len(centres) < 4:
        return {"unaligned": unaligned, "aligned": None, "slice_count": len(centres)}

    us = np.array([c[0] for c in centres], dtype=np.float64)
    cs = np.array([c[1] for c in centres], dtype=np.float64)
    inside = (u >= us.min()) & (u <= us.max())
    interp_centres = np.interp(u[inside], us, cs)
    aligned_v = v[inside] - interp_centres
    xa, ya, wa = _profile(aligned_v, vals[inside])
    aligned = _fit_logistic(xa, ya, wa)

    mat = np.vstack([us, np.ones_like(us)]).T
    trend = np.linalg.lstsq(mat, cs, rcond=None)[0]
    residual = cs - (trend[0] * us + trend[1])
    aligned["centreline_wander_std_px"] = float(residual.std())
    aligned["centreline_wander_peak_to_peak_px"] = float(residual.max() - residual.min())
    aligned["aligned_sample_count"] = int(inside.sum())
    return {"unaligned": unaligned, "aligned": aligned, "slice_count": len(centres)}


def _clean_detail(out):
    """Drop unsupported NaN octave entries rather than emitting invalid numbers."""
    for key in ("rms_by_scale", "variance_by_scale"):
        out[key] = {k: (float(v) if np.isfinite(v) else None) for k, v in out[key].items()}
    return out


def _detail_roi(lum, mask, scales):
    """detail_at_scales on the mask bounding box; mathematically identical here.

    Windows accepted by the shared primitive lie entirely inside the mask, so
    pixels outside the mask bounding box can never contribute. Cropping simply
    avoids repeated full-image integral images on the 5160x3440 reference.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("empty detail region")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    out = detail_at_scales(lum[y0:y1, x0:x1], mask[y0:y1, x0:x1], scales=scales)
    return _clean_detail(out)


def _warm_blue_detail_roi(img_u8, lut, mask, scales):
    """detail_at_scales on a cropped linear R-minus-B opponent plane.

    The warm-versus-blue opponent plane is a diagnostic for bottom visibility:
    the stones in these references are warm against blue/cyan water and sky
    reflection. It is not an albedo or water-property measurement.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("empty detail region")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = img_u8[y0:y1, x0:x1, :3]
    opponent = lut[crop[:, :, 0]].astype(np.float64) - lut[crop[:, :, 2]].astype(np.float64)
    out = detail_at_scales(opponent, mask[y0:y1, x0:x1], scales=scales)
    return _clean_detail(out)


def _fit_confidence(base, fit):
    aligned = fit.get("aligned") or fit["unaligned"]
    quality = max(0.35, 1.0 - min(float(aligned["fit_rmse_over_amplitude"]), 0.65))
    if fit.get("aligned") is None:
        quality *= 0.75
    return float(max(0.2, min(0.9, base * quality)))


def _reflection_measurements(img_u8, lut, lum, masks, annotation):
    out = []
    grouped = _group_regions(annotation, "reflection_pair", "pair")
    sky_pairs = []
    for pair in sorted(grouped):
        regs = grouped[pair]
        sources = [r for r in regs if r.get("attributes", {}).get("side") == "source"]
        reflections = [r for r in regs if r.get("attributes", {}).get("side") == "reflection"]
        if not sources or not reflections:
            continue
        src_mask = _union_masks(masks, sources)
        refl_mask = _union_masks(masks, reflections)
        src = _colour_summary(img_u8, lut, lum, src_mask)
        refl = _colour_summary(img_u8, lut, lum, refl_mask)
        attrs = reflections[0].get("attributes", {})
        feature = attrs.get("feature", "feature")
        state = attrs.get("reflection_state", "unclassified")
        src_rgb = src["mean_rgb_linear"]
        refl_rgb = refl["mean_rgb_linear"]
        lum_ratio = refl["mean_luminance"] / max(src["mean_luminance"], 1e-12)
        sat_ratio = refl["rgb_span_saturation_proxy"] / max(src["rgb_span_saturation_proxy"], 1e-12)
        ids = [r["id"] for r in sources + reflections]
        value = {
            "feature": feature,
            "reflection_state": state,
            "source_mean_luminance": src["mean_luminance"],
            "reflection_mean_luminance": refl["mean_luminance"],
            "reflection_over_source_luminance": float(lum_ratio),
            "reflection_minus_source_luminance": float(refl["mean_luminance"] - src["mean_luminance"]),
            "source_mean_rgb_linear": src_rgb,
            "reflection_mean_rgb_linear": refl_rgb,
            "reflection_over_source_rgb": [float(refl_rgb[i] / max(src_rgb[i], 1e-12)) for i in range(3)],
            "source_blue_over_red": src["blue_over_red"],
            "reflection_blue_over_red": refl["blue_over_red"],
            "source_green_over_red": src["green_over_red"],
            "reflection_green_over_red": refl["green_over_red"],
            "source_rgb_span_saturation_proxy": src["rgb_span_saturation_proxy"],
            "reflection_rgb_span_saturation_proxy": refl["rgb_span_saturation_proxy"],
            "saturation_proxy_reflection_over_source": float(sat_ratio),
        }
        base_conf = min([r.get("confidence", 0.5) for r in sources + reflections])
        out.append(
            measurement(
                f"reflection_contrast_{pair}",
                f"How much darker and desaturated is the {feature} reflection than its source in {state} water?",
                "reflection_contrast",
                ids,
                "Mean linearized sRGB channels and relative luminance are averaged independently inside the annotated source and reflection regions. Ratios are reflection divided by source; the saturation proxy is (maxRGB-minRGB)/meanRGB on region means, not a colorimetric saturation standard.",
                "relative luminance, linear RGB channel values, and dimensionless ratios",
                value,
                src["sample_count"] + refl["sample_count"],
                base_conf,
                assumptions=["the paired polygons represent the same kind of scene element even though perspective prevents exact pointwise correspondence"],
                limitations=["display-referred photograph only; reflection colour can include bottom transmission, water colour and sky glare in addition to surface reflection"],
            )
        )
        if feature == "sky":
            sky_pairs.append((pair, float(lum_ratio), src["sample_count"] + refl["sample_count"], ids))
    if sky_pairs:
        all_ids = [rid for _pair, _ratio, _count, ids in sky_pairs for rid in ids]
        out.append(
            measurement(
                "reflected_sky_to_direct_sky_luminance_ratio",
                "What is the reflected-sky to direct-sky luminance ratio at the water surface?",
                "sky_reflection_luminance_ratio",
                all_ids,
                "For each sky pair, the mean relative luminance of the annotated reflected sky region is divided by the mean of its paired direct sky region. This is reported as an image-space ratio only.",
                "dimensionless ratio of relative luminance",
                {pair: ratio for pair, ratio, _count, _ids in sky_pairs},
                int(sum(count for _pair, _ratio, count, _ids in sky_pairs)),
                min(0.85, min(r.get("confidence", 0.5) for r in annotation["regions"] if r["id"] in all_ids)),
                limitations=["not a Fresnel coefficient; no incidence angle, exposure calibration, polarisation state or scene radiance is available"],
            )
        )
    return out


def _edge_measurements(lum, masks, annotation):
    out = []
    grouped = _group_regions(annotation, "edge_strip", "pair")
    pair_summaries = {}
    pair_confidences = []
    total_samples = 0
    for pair in sorted(grouped):
        regs = grouped[pair]
        sources = [r for r in regs if r.get("attributes", {}).get("side") == "source"]
        reflections = [r for r in regs if r.get("attributes", {}).get("side") == "reflection"]
        if not sources or not reflections:
            continue
        src_reg = sources[0]
        refl_reg = reflections[0]
        try:
            src_fit = _fit_strip_transition(lum, masks[src_reg["id"]], src_reg["attributes"]["profile_axis"])
            refl_fit = _fit_strip_transition(lum, masks[refl_reg["id"]], refl_reg["attributes"]["profile_axis"])
        except (KeyError, ValueError) as exc:
            out.append(
                unavailable(
                    f"edge_transition_{pair}",
                    f"How much softer is the reflected {pair} boundary than its source boundary?",
                    f"edge fit failed: {exc}",
                    regions=[src_reg["id"], refl_reg["id"]],
                    kind="edge_transition_width",
                )
            )
            continue
        src_local = (src_fit.get("aligned") or src_fit["unaligned"])["width_px"]
        refl_local = (refl_fit.get("aligned") or refl_fit["unaligned"])["width_px"]
        attrs = refl_reg.get("attributes", {})
        state = attrs.get("reflection_state", "unclassified")
        feature = attrs.get("feature", "feature")

        def pack(fit):
            val = {
                "unaligned_width_px": fit["unaligned"]["width_px"],
                "unaligned_fit_rmse_over_amplitude": fit["unaligned"]["fit_rmse_over_amplitude"],
                "unaligned_endpoint_luminance_low": fit["unaligned"]["endpoint_luminance_low"],
                "unaligned_endpoint_luminance_high": fit["unaligned"]["endpoint_luminance_high"],
                "valid_centreline_slices": int(fit["slice_count"]),
            }
            if fit.get("aligned") is not None:
                val.update(
                    {
                        "slice_aligned_width_px": fit["aligned"]["width_px"],
                        "slice_aligned_fit_rmse_over_amplitude": fit["aligned"]["fit_rmse_over_amplitude"],
                        "slice_aligned_endpoint_luminance_low": fit["aligned"]["endpoint_luminance_low"],
                        "slice_aligned_endpoint_luminance_high": fit["aligned"]["endpoint_luminance_high"],
                        "centreline_wander_std_px": fit["aligned"]["centreline_wander_std_px"],
                        "centreline_wander_peak_to_peak_px": fit["aligned"]["centreline_wander_peak_to_peak_px"],
                    }
                )
            return val

        ids = [src_reg["id"], refl_reg["id"]]
        base_conf = min(float(src_reg.get("confidence", 0.5)), float(refl_reg.get("confidence", 0.5)))
        conf = min(_fit_confidence(base_conf, src_fit), _fit_confidence(base_conf, refl_fit))
        pair_confidences.append(conf)
        value = {
            "feature": feature,
            "reflection_state": state,
            "source": pack(src_fit),
            "reflection": pack(refl_fit),
            "reflection_over_source_slice_aligned_width": float(refl_local / max(src_local, 1e-12)),
            "reflection_over_source_unaligned_width": float(refl_fit["unaligned"]["width_px"] / max(src_fit["unaligned"]["width_px"], 1e-12)),
        }
        samples = int(masks[src_reg["id"]].sum() + masks[refl_reg["id"]].sum())
        total_samples += samples
        pair_summaries[pair] = {
            "reflection_state": state,
            "source_slice_aligned_width_px": float(src_local),
            "reflection_slice_aligned_width_px": float(refl_local),
            "width_ratio_reflection_over_source": float(refl_local / max(src_local, 1e-12)),
        }
        out.append(
            measurement(
                f"edge_transition_{pair}",
                f"How much softer is the reflected {feature} boundary than the corresponding source boundary in {state} water?",
                "edge_transition_width",
                ids,
                "Each oriented strip is projected perpendicular to the annotated boundary. A sigmoid is fit to the direct aggregate profile and, independently, to a slice-aligned profile made by estimating midpoint positions in 14 px along-boundary slices. Widths are the sigmoid 10–90% widths. Residual centreline wander is reported separately.",
                "pixels along the image-space profile axis; luminance in relative units; ratios dimensionless",
                value,
                samples,
                conf,
                assumptions=["the annotated strip straddles the intended source or reflected boundary and the profile axis is approximately perpendicular to it"],
                limitations=["natural silhouette roughness, perspective distortion and ripple-induced geometric displacement remain confounded with optical softness; slice alignment reduces but does not remove that confound"],
            )
        )
    if len(pair_summaries) > 1:
        ids = [r["id"] for regs in grouped.values() for r in regs]
        out.append(
            measurement(
                "reflected_edge_softness_across_water",
                "Does reflection-edge softening vary between calm-mirror and ripple-distorted parts of the water?",
                "edge_softness_comparison",
                ids,
                "The slice-aligned source/reflection width ratios from all edge-strip pairs are collected and keyed by their annotated reflection state.",
                "pixels and dimensionless width ratios",
                pair_summaries,
                total_samples,
                min(0.62, min(pair_confidences)),
                limitations=["different pairs cover different source features, so state-to-state variation is partly feature-dependent"],
            )
        )
    return out


def _shoreline_measurements(lum, masks, annotation):
    regs = [r for r in annotation["regions"] if _measurement_tag(r) == "shoreline_strip"]
    if not regs:
        return [
            unavailable(
                "shoreline_rock_water_transition_width",
                "How sharp is the luminance transition where rock meets the water surface?",
                "No clean rock-to-water shoreline strip was annotated in this image; the visible margins are vegetation, overhanging grass or otherwise unsuitable for a like-for-like rock boundary measurement.",
                kind="edge_transition_width",
            )
        ]
    out = []
    for reg in regs:
        try:
            fit = _fit_strip_transition(lum, masks[reg["id"]], reg["attributes"]["profile_axis"])
        except (KeyError, ValueError) as exc:
            out.append(
                unavailable(
                    f"shoreline_transition_width_{reg['id']}",
                    "How sharp is the luminance transition where rock meets the water surface?",
                    f"shoreline strip fit failed: {exc}",
                    regions=[reg["id"]],
                    kind="edge_transition_width",
                )
            )
            continue
        aligned = fit.get("aligned") or fit["unaligned"]
        value = {
            "unaligned_width_px": fit["unaligned"]["width_px"],
            "slice_aligned_width_px": aligned["width_px"],
            "fit_rmse_over_amplitude": aligned["fit_rmse_over_amplitude"],
            "endpoint_luminance_low": aligned["endpoint_luminance_low"],
            "endpoint_luminance_high": aligned["endpoint_luminance_high"],
        }
        if fit.get("aligned") is not None:
            value["centreline_wander_std_px"] = fit["aligned"]["centreline_wander_std_px"]
            value["centreline_wander_peak_to_peak_px"] = fit["aligned"]["centreline_wander_peak_to_peak_px"]
        out.append(
            measurement(
                f"shoreline_transition_width_{reg['id']}",
                "How sharp is the luminance transition where the rocky shoreline meets the water surface?",
                "shoreline_transition_width",
                [reg["id"]],
                "The shoreline strip is projected perpendicular to the waterline and fit with the same unaligned and slice-aligned sigmoid transition-width estimator used for reflection edges.",
                "pixels along the image-space profile axis; luminance in relative units",
                value,
                int(masks[reg["id"]].sum()),
                _fit_confidence(float(reg.get("confidence", 0.6)), fit),
                limitations=["the far shoreline is seen at a shallow angle and contains mixed rock, sand, vegetation and water pixels; texture raises the fit residual"],
            )
        )
    return out


def _water_colour_measurements(img_u8, lut, lum, masks, annotation):
    grouped = _group_regions(annotation, "water_class", "water_class")
    if not grouped:
        return []
    order = ["near_shore_shallow", "deep_water", "reflection_dominated", "sky_glare"]
    classes = [c for c in order if c in grouped] + sorted(c for c in grouped if c not in order)
    summaries = {}
    ids_by_class = {}
    out = []
    for cls in classes:
        regs = grouped[cls]
        mask = _union_masks(masks, regs)
        summaries[cls] = _colour_summary(img_u8, lut, lum, mask)
        ids = [r["id"] for r in regs]
        ids_by_class[cls] = ids
        s = summaries[cls]
        out.append(
            measurement(
                f"water_colour_{cls}",
                f"What are the mean linearized colour direction and luminance of the {cls} water class?",
                "water_colour_summary",
                ids,
                "Mean exact-sRGB-linearized R, G, B and relative luminance are computed inside the annotated class mask. Channel direction is reported as blue/red and green/red ratios; saturation proxy is (maxRGB-minRGB)/meanRGB.",
                "relative luminance, linear RGB channel values, and dimensionless channel ratios",
                {
                    "mean_luminance": s["mean_luminance"],
                    "median_luminance": s["median_luminance"],
                    "p5_luminance": s["p5_luminance"],
                    "p95_luminance": s["p95_luminance"],
                    "std_luminance": s["std_luminance"],
                    "mean_rgb_linear": s["mean_rgb_linear"],
                    "blue_over_red": s["blue_over_red"],
                    "green_over_red": s["green_over_red"],
                    "rgb_span_saturation_proxy": s["rgb_span_saturation_proxy"],
                },
                s["sample_count"],
                min(r.get("confidence", 0.5) for r in regs),
                limitations=["classes are visual appearance classes, not physical water types; reflections, bottom transmission and surface glare can coexist in one polygon"],
            )
        )
    shifts = {}
    for i, a in enumerate(classes):
        for b in classes[i + 1 :]:
            sa, sb = summaries[a], summaries[b]
            shifts[f"{a}__to__{b}"] = {
                "mean_luminance_ratio_b_over_a": float(sb["mean_luminance"] / max(sa["mean_luminance"], 1e-12)),
                "mean_luminance_delta_b_minus_a": float(sb["mean_luminance"] - sa["mean_luminance"]),
                "blue_over_red_delta_b_minus_a": float(sb["blue_over_red"] - sa["blue_over_red"]),
                "green_over_red_delta_b_minus_a": float(sb["green_over_red"] - sa["green_over_red"]),
                "saturation_proxy_delta_b_minus_a": float(sb["rgb_span_saturation_proxy"] - sa["rgb_span_saturation_proxy"]),
            }
    all_ids = [rid for cls in classes for rid in ids_by_class[cls]]
    out.append(
        measurement(
            "water_colour_class_shifts",
            "How does water colour and luminance shift between shallow, visually deep, reflection-dominated and sky-glare classes?",
            "water_colour_shift",
            all_ids,
            "Pairwise differences and luminance ratios are computed between the mean linearized colour-direction summaries of the annotated water-appearance classes.",
            "relative luminance differences, dimensionless luminance ratios and dimensionless channel-ratio differences",
            shifts,
            int(sum(summaries[c]["sample_count"] for c in classes)),
            min(0.66, min(float(r.get("confidence", 0.5)) for cls in classes for r in grouped[cls])),
            limitations=["class polygons are representative patches rather than an exhaustive segmentation; spatial illumination gradients contribute to the shifts"],
        )
    )
    return out


def _bottom_detail_measurement(img_u8, lut, lum, masks, annotation):
    regs = [r for r in annotation["regions"] if _measurement_tag(r) == "bottom_depth_zone" and r.get("depth_order") is not None]
    regs = sorted(regs, key=lambda r: r["depth_order"])
    if len(regs) < 2:
        return [
            unavailable(
                "bottom_detail_by_depth_ordinal",
                "How quickly does visible bottom detail vanish as ordinal water depth increases?",
                "Fewer than two ordinal visible-bottom zones could be cleanly annotated in this image; visible-bottom structure is absent, too fragmented, or too reflection-contaminated for a supported ordinal detail-loss profile.",
                regions=[r["id"] for r in regs],
                kind="detail_spectrum",
            )
        ]
    scales = (2, 4, 8, 16, 32)
    zones = []
    total_samples = 0
    for reg in regs:
        mask = masks[reg["id"]]
        summary = luminance_summary(lum, mask)
        detail = _detail_roi(lum, mask, scales)
        opponent_detail = _warm_blue_detail_roi(img_u8, lut, mask, scales)
        n = int(mask.sum())
        total_samples += n
        zones.append(
            {
                "region": reg["id"],
                "depth_order": int(reg["depth_order"]),
                "mean_luminance": float(summary["mean"]),
                "luminance_contrast_p95_minus_p5": float(summary["p95"] - summary["p5"]),
                "std_luminance": float(summary["std"]),
                "detail_rms_by_scale_px": detail["rms_by_scale"],
                "warm_minus_blue_detail_rms_by_scale_px": opponent_detail["rms_by_scale"],
                "detail_sample_count_by_scale": {k: int(v) for k, v in detail["sample_count_by_scale"].items()},
                "warm_minus_blue_detail_sample_count_by_scale": {k: int(v) for k, v in opponent_detail["sample_count_by_scale"].items()},
                "region_sample_count": n,
            }
        )
    first = zones[0]
    ratios = []
    for previous_zone, zone in zip(zones[:-1], zones[1:]):
        rscale = {}
        opscale = {}
        rprev = {}
        opprev = {}
        for s in scales:
            key = str(s)
            a = zone["detail_rms_by_scale_px"].get(key)
            b = first["detail_rms_by_scale_px"].get(key)
            bp = previous_zone["detail_rms_by_scale_px"].get(key)
            rscale[key] = float(a / b) if a is not None and b not in (None, 0.0) else None
            rprev[key] = float(a / bp) if a is not None and bp not in (None, 0.0) else None
            ao = zone["warm_minus_blue_detail_rms_by_scale_px"].get(key)
            bo = first["warm_minus_blue_detail_rms_by_scale_px"].get(key)
            bop = previous_zone["warm_minus_blue_detail_rms_by_scale_px"].get(key)
            opscale[key] = float(ao / bo) if ao is not None and bo not in (None, 0.0) else None
            opprev[key] = float(ao / bop) if ao is not None and bop not in (None, 0.0) else None
        ratios.append(
            {
                "depth_order": zone["depth_order"],
                "detail_rms_ratio_to_order_1_by_scale_px": rscale,
                "detail_rms_ratio_to_previous_ordinal_by_scale_px": rprev,
                "warm_minus_blue_detail_rms_ratio_to_order_1_by_scale_px": opscale,
                "warm_minus_blue_detail_rms_ratio_to_previous_ordinal_by_scale_px": opprev,
                "luminance_contrast_ratio_to_order_1": float(zone["luminance_contrast_p95_minus_p5"] / max(first["luminance_contrast_p95_minus_p5"], 1e-12)),
                "luminance_contrast_ratio_to_previous_ordinal": float(zone["luminance_contrast_p95_minus_p5"] / max(previous_zone["luminance_contrast_p95_minus_p5"], 1e-12)),
            }
        )
    monotonic_detail = {}
    monotonic_opponent = {}
    for s in scales:
        key = str(s)
        seq = [z["detail_rms_by_scale_px"].get(key) for z in zones]
        oseq = [z["warm_minus_blue_detail_rms_by_scale_px"].get(key) for z in zones]
        monotonic_detail[key] = bool(all(a is not None and b is not None and b <= a for a, b in zip(seq[:-1], seq[1:])))
        monotonic_opponent[key] = bool(all(a is not None and b is not None and b <= a for a, b in zip(oseq[:-1], oseq[1:])))
    contrast_seq = [z["luminance_contrast_p95_minus_p5"] for z in zones]
    trend_flags = {
        "detail_rms_monotonic_decrease_by_scale_px": monotonic_detail,
        "warm_minus_blue_detail_rms_monotonic_decrease_by_scale_px": monotonic_opponent,
        "luminance_contrast_monotonic_decrease": bool(all(b <= a for a, b in zip(contrast_seq[:-1], contrast_seq[1:]))),
    }
    return [
        measurement(
            "bottom_detail_by_depth_ordinal",
            "How quickly do visible-bottom detail and luminance contrast vanish as ordinal water depth increases?",
            "detail_spectrum",
            [r["id"] for r in regs],
            "For every ordinal bottom zone, luminance contrast is p95 minus p5 and detail energy is the shared difference-of-boxes RMS at 2, 4, 8, 16 and 32 px scales. The same octave measurement is also evaluated on a linear R-minus-B opponent plane as a warm-stone versus blue-water diagnostic. Ratios are relative to depth_order 1, and monotonic-decrease flags state whether each measured sequence actually vanishes monotonically. The deepest annotated zone is the transition where bottom visibility becomes intermittent or disappears.",
            "relative luminance for luminance contrast and detail RMS; linear channel difference for opponent detail RMS; dimensionless ratios to depth_order 1; scales in pixels",
            {"zones": zones, "relative_to_depth_order_1": ratios, "trend_flags": trend_flags},
            total_samples,
            min(0.68, min(float(r.get("confidence", 0.5)) for r in regs)),
            assumptions=["the annotated ordinal sequence monotonically represents decreasing visual bottom access; depth_order 1 means shallowest visible bottom, not a physical depth"],
            limitations=["perspective changes stone size with image position, and surface reflection/ripple texture contributes to luminance detail in the deeper ordinals; the profile is therefore not a pure attenuation curve", "the R-minus-B opponent plane is only a diagnostic separation of warm stones from blue water/reflection, not an albedo, turbidity or physical water-property measurement"],
        )
    ]


def _ripple_measurement(lum, masks, annotation):
    grouped = _group_regions(annotation, "ripple_patch", "ripple_state")
    if not grouped:
        return []
    scales = (2, 4, 8, 16)
    states = {}
    ids = []
    total_samples = 0
    confs = []
    for state in sorted(grouped):
        regs = grouped[state]
        mask = _union_masks(masks, regs)
        summary = luminance_summary(lum, mask)
        detail = _detail_roi(lum, mask, scales)
        n = int(mask.sum())
        ids.extend(r["id"] for r in regs)
        total_samples += n
        confs.extend(float(r.get("confidence", 0.5)) for r in regs)
        states[state] = {
            "mean_luminance": float(summary["mean"]),
            "luminance_contrast_p95_minus_p5": float(summary["p95"] - summary["p5"]),
            "std_luminance": float(summary["std"]),
            "detail_rms_by_scale_px": detail["rms_by_scale"],
            "detail_sample_count_by_scale": {k: int(v) for k, v in detail["sample_count_by_scale"].items()},
            "region_sample_count": n,
        }
    value = {"states": states}
    limitations = ["surface detail also includes reflected-object texture and visible-bottom texture; the comparison is a surface-appearance statistic, not a wind-speed measurement"]
    if "rippled" in states and "calm" in states:
        ratios = {}
        for s in scales:
            key = str(s)
            a = states["rippled"]["detail_rms_by_scale_px"].get(key)
            b = states["calm"]["detail_rms_by_scale_px"].get(key)
            ratios[key] = float(a / b) if a is not None and b not in (None, 0.0) else None
        value["rippled_over_calm_detail_rms_ratio_by_scale_px"] = ratios
        value["rippled_over_calm_luminance_contrast_ratio"] = float(
            states["rippled"]["luminance_contrast_p95_minus_p5"] / max(states["calm"]["luminance_contrast_p95_minus_p5"], 1e-12)
        )
    else:
        limitations.append("both calm and rippled states were not annotated, so no ratio is available")
    return [
        measurement(
            "ripple_glitter_detail_comparison",
            "How much fine-scale detail energy and luminance contrast distinguish wind-rippled or glittering water from calmer water?",
            "ripple_detail_spectrum",
            ids,
            "Difference-of-boxes detail RMS is measured at 2, 4, 8 and 16 px in each annotated surface-state patch, together with p95-minus-p5 luminance contrast. Rippled/calm ratios are reported when both states exist.",
            "relative luminance for detail RMS and contrast; dimensionless ratios; scales in pixels",
            value,
            total_samples,
            min(confs) if confs else 0.5,
            limitations=limitations,
        )
    ]


def _realness_elements(annotation):
    stem = os.path.basename(annotation.get("image", {}).get("file", "")).rsplit(".", 1)[0]
    if stem == "clear-mountain-lake-with-rocky-shallows":
        return [
            "tree and rock reflections remain vertically coherent but are darker, lower contrast and visibly pulled into fine ripple structure",
            "calm water near the far shore acts close to a mirror while the right-hand open water breaks the same kinds of reflections into glittering horizontal texture",
            "the reflected sky forms a broad bright wedge that veils, but does not erase, the submerged stones beneath it",
            "submerged stones stay visible through large parts of the lake, with their contrast and fine detail fading ordinally toward the reflection-dominated reach",
            "the far rocky shoreline terminates in a narrow, high-contrast waterline rather than a broad painted blend",
            "water colour shifts between warm stone-influenced shallows, green reflection-dominated lanes and pale cyan sky-glare/open-water areas",
        ]
    if stem == "reflective-alpine-pool-beneath-cloudy-peaks":
        return [
            "cloud and peak reflections follow the serpentine shape of the pool rather than forming a geometrically perfect mirrored copy",
            "the broad pool centre is calm enough to preserve cloud structure, while the narrow neck carries fine horizontal ripple texture",
            "submerged stones remain visible through the dark reflected mountain in the foreground water",
            "overhanging grasses create ragged dark contact edges and broken reflections along the pool margin",
            "bright cloud reflection forms a convincing glare lane whose edges are warped and interrupted by the reflected ridge",
            "white flowers and grass reflections break up the far water edge at small scale, avoiding a perfectly clean artificial boundary",
        ]
    return []


def analyze(img_u8, annotation, meta):
    """Measure annotated lake/pool regions. `meta` is intentionally unused."""
    del meta
    ctx = prepare(img_u8, annotation)
    lum, masks = ctx["lum"], ctx["masks"]
    lut = linearize_srgb(np.arange(256, dtype=np.uint8))

    out = []
    out.extend(_reflection_measurements(img_u8, lut, lum, masks, annotation))
    out.extend(_edge_measurements(lum, masks, annotation))
    out.extend(_shoreline_measurements(lum, masks, annotation))
    out.extend(_water_colour_measurements(img_u8, lut, lum, masks, annotation))
    out.extend(_ripple_measurement(lum, masks, annotation))
    out.extend(_bottom_detail_measurement(img_u8, lut, lum, masks, annotation))
    return {"measurements": out, "realness_elements": _realness_elements(annotation)}
