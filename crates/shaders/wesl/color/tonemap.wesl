// Display transforms (tonemapping) and the sRGB transfer function. Level 0 shader library.
//
// Plain WGSL: no bindings, no imports, no conditional compilation, so the file concatenates
// into any module today and can become a WESL module later without edits. Every name carries
// a `tonemap_` / `srgb_` / `luminance_` prefix so concatenation cannot collide with host code.
// The Rust mirror is `shaders::color::tonemap`; the expression order and every constant's
// decimal digits are identical, and `tools/conformance` compares the two on the GPU.
//
// CONTRACT
//   Input   linear Rec.709 / sRGB-primaries scene radiance, AFTER exposure (that is
//           radiance x pre-exposure x exposure compensation, decision 0008 s5), where 0.18 is
//           middle grey and 1.0 is NOT white: the operators map [0, inf) to [0, 1).
//           Negative or NaN input is not supported; clamp upstream.
//   Output  display-linear Rec.709 in [0, 1], BEFORE the sRGB OETF (`srgb_encode`).
//
// DEVIATIONS FROM THE SOURCES (each marked where it happens)
//   - `tonemap_reinhard_luminance`: black maps to black (the source divides 0 by 0).
//   - `tonemap_reinhard_luminance`, `tonemap_somewhat_boring_display_transform`: a final
//     per-channel saturate, because both can exceed 1 on saturated colours, and this library
//     promises [0, 1] output.
//   - Constants that the sources compute (0.8 - 0.04, 1/2.4, ...) are written as decimal
//     literals so the Rust mirror cannot round differently from a shader compiler.
//
// SOURCES AND LICENCES (full texts under `third_party/`, summary in `THIRD_PARTY.md`)
//   Bevy v0.20.1 (tag; commit a0577b5c6a7b208719dd761c5c6a7a539e472a97),
//     crates/bevy_core_pipeline/src/tonemapping.wesl
//     MIT OR Apache-2.0; elected MIT. Copyright "Bevy Contributors" (the Bevy MIT text carries
//     no copyright line). third_party/bevy/LICENSE-MIT
//   Stephen Hill / MJP BakingLab ACES.hlsl: MIT, Copyright (c) 2016 MJP.
//     third_party/bakinglab/LICENSE
//   Khronos PBR Neutral: Apache-2.0, Copyright 2024 The Khronos Group Inc.
//     third_party/khronos-tonemapping/LICENSE-Apache-2.0.txt
//   Minimal AgX (Benjamin Wrensch, iolite): MIT, Copyright (c) 2024 Missing Deadlines.
//     third_party/iolite/LICENSE

// ---------------------------------------------------------------------------------------------
// Luminance (Rec.709 weights)
// Source: Bevy tonemapping.wesl:234-238 (`tonemapping_luminance`). MIT (Bevy).
// ---------------------------------------------------------------------------------------------

/// Relative luminance of linear Rec.709 `rgb`: dot with (0.2126, 0.7152, 0.0722).
fn luminance_rec709(rgb: vec3f) -> f32 {
    return dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
}

// ---------------------------------------------------------------------------------------------
// sRGB transfer function (IEC 61966-2-1), exact piecewise form
// Written from the standard; no third-party code.
// ---------------------------------------------------------------------------------------------

/// Linear -> sRGB-encoded, clamping the input to [0, 1] first. Not for HDR output formats.
fn srgb_encode(linear: vec3f) -> vec3f {
    let c = clamp(linear, vec3f(0.0), vec3f(1.0));
    // pow() is only defined for positive bases, and select() evaluates both arms, so the
    // power arm never sees values below the knee.
    let hi = 1.055 * pow(max(c, vec3f(0.0031308)), vec3f(0.4166666666666667)) - 0.055;
    let lo = c * 12.92;
    return select(hi, lo, c <= vec3f(0.0031308));
}

/// sRGB-encoded -> linear, clamping the input to [0, 1] first.
fn srgb_decode(encoded: vec3f) -> vec3f {
    let c = clamp(encoded, vec3f(0.0), vec3f(1.0));
    let hi = pow((max(c, vec3f(0.04045)) + 0.055) / 1.055, vec3f(2.4));
    let lo = c / 12.92;
    return select(hi, lo, c <= vec3f(0.04045));
}

// ---------------------------------------------------------------------------------------------
// Reinhard on luminance
// Source: Bevy tonemapping.wesl:228-249 (`tonemapping_reinhard_luminance`,
//   `tonemapping_change_luminance`). MIT (Bevy). Reinhard et al. 2002, applied to luminance so
//   hue and saturation are kept (per-channel Reinhard oversaturates).
// Deviation: the source scales by l_new / l_in, which is 0/0 for black. l_new / l_in is
//   exactly 1 / (1 + l_in), so that is used instead. A final saturate keeps the [0, 1] contract.
// ---------------------------------------------------------------------------------------------

fn tonemap_reinhard_luminance(rgb: vec3f) -> vec3f {
    let l = luminance_rec709(rgb);
    return clamp(rgb * (1.0 / (1.0 + l)), vec3f(0.0), vec3f(1.0));
}

// ---------------------------------------------------------------------------------------------
// ACES, Stephen Hill's RRT + ODT fit
// Source: Bevy tonemapping.wesl:95-140 (`RRTAndODTFit`, `ACESFitted`), which follows
//   https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
//   "The code in this file was originally written by Stephen Hill (@self_shadow), who deserves
//   all credit for coming up with this fit and implementing it." Licence: BakingLab states
//   "All code licensed under the MIT license"; its LICENSE is MIT, Copyright (c) 2016 MJP
//   (checked against the upstream repository). Bevy's copy: MIT OR Apache-2.0.
// Matrices below are the rows of the HLSL matrices: out_i = dot(row_i, v).
// ---------------------------------------------------------------------------------------------

fn tonemap_aces_fit(v: vec3f) -> vec3f {
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

fn tonemap_aces_fitted(rgb: vec3f) -> vec3f {
    // sRGB => XYZ => D65_2_D60 => AP1 => RRT_SAT
    let c = vec3f(
        dot(rgb, vec3f(0.59719, 0.35458, 0.04823)),
        dot(rgb, vec3f(0.07600, 0.90834, 0.01566)),
        dot(rgb, vec3f(0.02840, 0.13383, 0.83777)),
    );
    let f = tonemap_aces_fit(c);
    // ODT_SAT => XYZ => D60_2_D65 => sRGB
    let o = vec3f(
        dot(f, vec3f(1.60475, -0.53108, -0.07367)),
        dot(f, vec3f(-0.10208, 1.10813, -0.00605)),
        dot(f, vec3f(-0.00327, -0.07276, 1.07602)),
    );
    return clamp(o, vec3f(0.0), vec3f(1.0));
}

// ---------------------------------------------------------------------------------------------
// Khronos PBR Neutral
// Source: Bevy tonemapping.wesl:255-301 (`tonemapping_pbr_neutral`), itself adapted from
//   https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/pbrNeutral.glsl
// Copyright 2024 The Khronos Group Inc.
// Licensed under the Apache License, Version 2.0; a copy is at
//   third_party/khronos-tonemapping/LICENSE-Apache-2.0.txt
// MODIFIED: translated from GLSL (via Bevy's WGSL) into this file; `0.8 - 0.04` and
//   `1 - start` are written as literals (0.76, 0.24); `mix` is written out; names changed.
//   The repository has no NOTICE file.
// Input is non-negative linear Rec.709; output is linear Rec.709 in [0, 1). Colours below 0.76
// after the toe are returned unchanged, so the operator is the identity for most of the range.
// ---------------------------------------------------------------------------------------------

fn tonemap_khronos_pbr_neutral(rgb: vec3f) -> vec3f {
    let start_compression = 0.76; // 0.8 - 0.04, `K_s`
    let desaturation = 0.15;      // `K_d`
    let d = 0.24;                 // 1 - start_compression

    let x = min(rgb.r, min(rgb.g, rgb.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    let offset_color = rgb - offset;

    let peak = max(offset_color.r, max(offset_color.g, offset_color.b));
    if peak < start_compression {
        return offset_color;
    }

    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    let scaled = offset_color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    // mix(scaled, vec3(new_peak), g)
    return scaled * (1.0 - g) + vec3f(new_peak) * g;
}

// ---------------------------------------------------------------------------------------------
// SomewhatBoringDisplayTransform
// Source: Bevy tonemapping.wesl:34-80 (`rgb_to_ycbcr`, `tonemap_curve`, `tonemap_curve3_`,
//   `somewhat_boring_display_transform`). By Tomasz Stachowiak; part of Bevy, MIT OR
//   Apache-2.0 (elected MIT).
// The curve is the `@else` branch of the source (1 - exp(-v)); its `@if(false)` rational
//   alternative is not ported.
// Deviation: a final saturate keeps the [0, 1] contract (saturated bright colours exceed 1).
// ---------------------------------------------------------------------------------------------

fn tonemap_sbdt_curve(v: f32) -> f32 {
    return 1.0 - exp(-v);
}

fn tonemap_sbdt_curve3(v: vec3f) -> vec3f {
    return vec3f(tonemap_sbdt_curve(v.r), tonemap_sbdt_curve(v.g), tonemap_sbdt_curve(v.b));
}

fn tonemap_somewhat_boring_display_transform(rgb: vec3f) -> vec3f {
    // rgb_to_ycbcr: out_i = dot(row_i, rgb)
    let ycbcr = vec3f(
        dot(rgb, vec3f(0.2126, 0.7152, 0.0722)),
        dot(rgb, vec3f(-0.1146, -0.3854, 0.5)),
        dot(rgb, vec3f(0.5, -0.4542, -0.0458)),
    );

    let bt = tonemap_sbdt_curve(length(ycbcr.yz) * 2.4);
    var desat = max((bt - 0.7) * 0.8, 0.0);
    desat *= desat;

    // mix(rgb, ycbcr.xxx, desat)
    let desat_col = rgb * (1.0 - desat) + vec3f(ycbcr.x) * desat;

    let tm_luma = tonemap_sbdt_curve(ycbcr.x);
    let tm0 = rgb * max(0.0, tm_luma / max(1e-5, luminance_rec709(rgb)));
    let tm1 = tonemap_sbdt_curve3(desat_col);

    // mix(tm0, tm1, bt * bt)
    let w = bt * bt;
    let mixed = tm0 * (1.0 - w) + tm1 * w;
    return clamp(mixed * 0.97, vec3f(0.0), vec3f(1.0));
}

// ---------------------------------------------------------------------------------------------
// AgX, analytic (no LUT)
// Source: "Minimal AgX Implementation", Benjamin Wrensch, https://iolite-engine.com/blog_posts/
//   minimal_agx_implementation. MIT, Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch);
//   third_party/iolite/LICENSE. Ported from the code inside that MIT header: the 6th-order
//   polynomial `agxDefaultContrastApprox`, the inset/outset matrices and the EV range. (The
//   7th-order variant in the post's appendix is outside the licensed block and is not used.)
// Upstream design: AgX by Troy Sobotka, https://github.com/sobotka/AgX. That repository has no
//   licence file; see THIRD_PARTY.md. This section is self-contained so it can be dropped.
// Default look only (no Golden/Punchy). The sigmoid is a polynomial fit to the AgX default
//   contrast curve (mean squared error 3.67e-6), so it is not identical to Blender's AgX.
// GLSL's `mat3 * v` with the written column order becomes out_i = dot(column-i-as-row, v)
//   below, i.e. the rows listed here are the rows of the mathematical matrix.
// Deviations: input is clamped to >= 0 before log2 (log2(0) is -inf); the sigmoid output is
//   clamped to >= 0 before the 2.2 power (the fit is -0.00232 at 0, which would be NaN); and
//   the result is saturated. Black maps to black.
// ---------------------------------------------------------------------------------------------

fn tonemap_agx_contrast(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn tonemap_agx(rgb: vec3f) -> vec3f {
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    // Inset.
    let v = max(rgb, vec3f(0.0));
    let inset = vec3f(
        dot(v, vec3f(0.842479062253094, 0.0784335999999992, 0.0792237451477643)),
        dot(v, vec3f(0.0423282422610123, 0.878468636469772, 0.0791661274605434)),
        dot(v, vec3f(0.0423756549057051, 0.0784336, 0.879142973793104)),
    );

    // Log2 encoding, then the sigmoid.
    let logged = clamp(log2(max(inset, vec3f(1e-10))), vec3f(min_ev), vec3f(max_ev));
    let normalized = (logged - min_ev) / (max_ev - min_ev);
    let sig = max(tonemap_agx_contrast(normalized), vec3f(0.0));

    // Outset, then the 2.2 display power back to display-linear.
    let outset = vec3f(
        dot(sig, vec3f(1.19687900512017, -0.0980208811401368, -0.0990297440797205)),
        dot(sig, vec3f(-0.0528968517574562, 1.15190312990417, -0.0989611768448433)),
        dot(sig, vec3f(-0.0529716355144438, -0.0980434501171241, 1.15107367264116)),
    );
    return clamp(pow(max(outset, vec3f(0.0)), vec3f(2.2)), vec3f(0.0), vec3f(1.0));
}

// Per-channel exponential shoulder for Explorer’s repeatable fixture captures.
fn tonemap_exponential(rgb: vec3f) -> vec3f {
    return 1.0 - exp(-rgb);
}
