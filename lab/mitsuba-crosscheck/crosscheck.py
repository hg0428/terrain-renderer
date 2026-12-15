"""Renders the canonical scenes of `crates/mesh/tests/local_lights.rs` (dump_the_mitsuba_scenes) in
Mitsuba 3 and compares them with our raster and path tracer. See README.md.

    python3 crosscheck.py DUMP_DIR [SPP [SCENE,SCENE...]]

Units: our nits are used as Mitsuba radiance without conversion (both are luminance per steradian
per unit area; the exposure is divided out of our frames). Run with the interpreter of an
environment that has `mitsuba` installed (`python -I`)."""
import math
import sys

import mitsuba as mi
import numpy as np

mi.set_variant("scalar_rgb")
W = H = 128
HEIGHT = 10.0
FOV_Y_DEG = math.degrees(1.0)
T = mi.ScalarTransform4f


def plane(bsdf):
    return {"type": "rectangle", "to_world": T().scale([20, 20, 1]), "bsdf": bsdf}


def sphere_light(radius, center, power_cd=None, radiance=None):
    L = radiance if radiance is not None else power_cd / (math.pi * radius**2)
    return {"type": "sphere", "center": center, "radius": radius, "emitter": {"type": "area", "radiance": L}}


def rect_light():
    # 2 x 1 m at z = 1.5 facing down, luminance 2000 nits.
    return {"type": "rectangle", "to_world": T().translate([0, 0, 1.5]).rotate([1, 0, 0], 180).scale([1.0, 0.5, 1.0]),
            "emitter": {"type": "area", "radiance": 2000.0},
            # Our lights are invisible to the camera and block nothing: a fully transparent mask
            # lets the camera see the plane below the rectangle (the emitter is one-sided, so its
            # back, which the camera sees, emits nothing).
            "bsdf": {"type": "mask", "opacity": 0.0, "material": {"type": "diffuse"}}}


LAMBERT = {"type": "diffuse", "reflectance": 1.0}
SUN_EL = math.radians(35)
SUN_R, SUN_D, SUN_LUX = 20.0, 1000.0, 1000.0

# name: (bsdf, emitters, comparable, note)
SCENES = {
    "lambert-sphere": (LAMBERT, {"light": sphere_light(0.2, [0, 0, 2], power_cd=1000.0)}, "exact", "white Lambert, 1000 cd sphere of radius 0.2 at 2 m"),
    "rough-sphere": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.25, "int_ior": 1.5, "diffuse_reflectance": 0.5},
                     {"light": sphere_light(0.2, [0, 0, 2], power_cd=1000.0)}, "differs by definition", "OpenPBR base 0.5, roughness 0.5, IOR 1.5 against roughplastic (alpha 0.25): the diffuse conventions differ (see README)"),
    "smooth-rect": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.04, "int_ior": 1.5, "diffuse_reflectance": 0.5},
                    {"light": rect_light()}, "differs by definition", "OpenPBR base 0.5, roughness 0.2, IOR 1.5 against roughplastic (alpha 0.04), 2 x 1 m rectangle"),
    "spec-sphere": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.25, "int_ior": 1.5, "diffuse_reflectance": 0.0},
                    {"light": sphere_light(0.2, [0, 0, 2], power_cd=1000.0)}, "differs by the multiple-scatter compensation", "specular lobe only: OpenPBR base colour 0, roughness 0.5, IOR 1.5 against single-scatter roughplastic with no diffuse"),
    "spec-rect": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.04, "int_ior": 1.5, "diffuse_reflectance": 0.0},
                  {"light": rect_light()}, "exact", "specular lobe only, roughness 0.2, 2 x 1 m rectangle"),
    "graze-rect": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.04, "int_ior": 1.5, "diffuse_reflectance": 0.0},
                   {"light": rect_light()}, "exact", "grazing view (cos 0.10 at the highlight), specular lobe only, roughness 0.2, 2 x 1 m rectangle"),
    "graze-rect-sharp": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.01, "int_ior": 1.5, "diffuse_reflectance": 0.0},
                         {"light": rect_light()}, "exact", "grazing view, specular lobe only, roughness 0.1 (alpha 0.01), 2 x 1 m rectangle"),
    "graze-sun": ({"type": "roughplastic", "distribution": "ggx", "alpha": 0.04, "int_ior": 1.5, "diffuse_reflectance": 0.0},
                  {"sun": sphere_light(SUN_R, [0, math.cos(math.radians(6)) * SUN_D, math.sin(math.radians(6)) * SUN_D],
                                       radiance=SUN_LUX / (math.pi * (SUN_R / SUN_D) ** 2))}, "exact",
                  "grazing view, specular lobe only, roughness 0.2, sun disc 1.15 degrees radius, 6 degrees up toward +y (the view's mirror)"),
    "furnace": (LAMBERT, {"sky": {"type": "constant", "radiance": 1.0}}, "exact", "white Lambert under a uniform unit sky"),
    "ggx-sun": ({"type": "roughconductor", "distribution": "ggx", "alpha": 0.25, "material": "none", "specular_reflectance": 0.9},
                {"sun": sphere_light(SUN_R, [math.cos(SUN_EL) * SUN_D, 0, math.sin(SUN_EL) * SUN_D],
                                     radiance=SUN_LUX / (math.pi * (SUN_R / SUN_D) ** 2))}, "approx",
                "OpenPBR metal 0.9 (F82 tint, multiple-scatter compensation), roughness 0.5 against single-scatter roughconductor with Fresnel 1 and reflectance 0.9 (at the 27.5 degree half angle of this view the OpenPBR Fresnel is also 0.9); a plane, not a sphere"),
}


# The camera poses of crates/mesh/tests/local_lights.rs (`Eye`): straight down from 10 m, or grazing
# (1 m up, 24 m back along -y, aimed at the plane 14.4 m out: cos of the view angle 0.10 at the centre).
EYE_DOWN = ([0, 0, HEIGHT], [0, 0, 0], [0, 1, 0])
EYE_GRAZING = ([0, -24, 1], [0, -14.4, 0], [0, 0, 1])


def scene(bsdf, emitters, spp, seed, depth=2, eye=EYE_DOWN):
    d = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": depth},
        "sensor": {
            "type": "perspective", "fov": FOV_Y_DEG, "fov_axis": "y",
            "to_world": T().look_at(origin=eye[0], target=eye[1], up=eye[2]),
            "sampler": {"type": "independent", "sample_count": spp, "seed": seed},
            "film": {"type": "hdrfilm", "width": W, "height": H, "rfilter": {"type": "gaussian", "stddev": 0.5}, "pixel_format": "rgb"},
        },
        "floor": plane(bsdf),
    }
    d.update(emitters)
    return mi.load_dict(d)


def render(name, spp):
    bsdf, emitters, _, _ = SCENES[name][:4]
    eye = EYE_GRAZING if name.startswith("graze") else EYE_DOWN
    # Two independent halves give the image and its noise.
    # One extra vertex for the camera ray's pass through the transparent rectangle.
    depth = 3 if name.endswith("rect") else 2
    scenes = [scene(bsdf, emitters, spp // 2, seed, depth, eye) for seed in (1, 2)]
    halves = [np.array(mi.render(sc, spp=spp // 2)) for sc in scenes]
    return halves[0], halves[1], emitter_mask(scenes[0])


def emitter_mask(sc):
    """Pixels where Mitsuba's camera sees an emitter shape (ours are invisible to the camera and
    block nothing), dilated by 3 pixels for the 2 px reconstruction filter."""
    sensor = sc.sensors()[0]
    seen = np.zeros((H, W), bool)
    for y in range(H):
        for x in range(W):
            ray, _ = sensor.sample_ray(0.0, 0.5, mi.ScalarPoint2f((x + 0.5) / W, (y + 0.5) / H), mi.ScalarPoint2f(0.5, 0.5))
            si = sc.ray_intersect(ray)
            seen[y, x] = si.is_valid() and si.shape.is_emitter() and "mask" not in str(si.shape.bsdf()).lower()
    out = seen.copy()
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            out |= np.roll(np.roll(seen, dy, axis=0), dx, axis=1)
    return out


def lum(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def blocks(a, n=8):
    return a.reshape(H // n, n, W // n, n).mean(axis=(1, 3))


def stats(a, b, mask):
    """Mean and max of |a - b| / b over `mask`: per pixel, and after 8 x 8 block means (noise down 8x)."""
    out = {}
    for label, (x, y, m) in {"pixel": (a, b, mask), "block8": (blocks(a * mask), blocks(b * mask), blocks(mask.astype(float)) > 0.99)}.items():
        rel = np.abs(x - y)[m] / y[m]
        out[label] = (rel.mean(), rel.max()) if rel.size else (float("nan"), float("nan"))
    out["bias"] = (a[mask].sum() / b[mask].sum()) - 1.0
    return out


def ggx_compensation(alpha, cv, f0):
    """1 + Fss (1 - Ess) / Ess (Turquin 2019), Ess the single-scatter GGX albedo at n.v = cv by
    quadrature, Fss = f0 + (1 - f0) / 21 (cosine-weighted Schlick average), as OpenPBR applies it."""
    n = 1500
    mu = (np.arange(n) + 0.5) / n          # cos of the light angle
    phi = (np.arange(n) + 0.5) / n * 2 * math.pi
    mu, phi = np.meshgrid(mu, phi, indexing="ij")
    sl = np.sqrt(1 - mu**2)
    l = np.stack([sl * np.cos(phi), sl * np.sin(phi), mu], -1)
    v = np.array([math.sqrt(1 - cv**2), 0, cv])
    h = l + v
    h /= np.linalg.norm(h, axis=-1, keepdims=True)
    a2 = alpha**2
    d = a2 / (math.pi * ((h[..., 2] ** 2) * (a2 - 1) + 1) ** 2)
    g1 = lambda c: 2 * c / (c + np.sqrt(a2 + (1 - a2) * c**2))
    ess = (d * g1(mu) * g1(cv) / (4 * mu * cv) * mu).sum() * (1 / n) * (2 * math.pi / n)
    fss = f0 + (1 - f0) / 21
    return 1 + fss * (1 - ess) / ess


def main():
    dump, spp = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    print(f"mitsuba {mi.__version__} scalar_rgb, {spp} spp per scene (two halves), gaussian filter sigma 0.5 px, path max_depth 2 (3 with the transparent rectangle)")
    for name, (_, _, kind, note) in ((n, v[:4]) for n, v in SCENES.items()):
        if only and name not in only:
            continue
        raster = np.fromfile(f"{dump}/{name}.raster.f32", dtype="<f4").reshape(H, W, 3)
        traced = np.fromfile(f"{dump}/{name}.traced.f32", dtype="<f4").reshape(H, W, 4)
        h1, h2, seen = render(name, spp)
        m = lum((h1 + h2) / 2)
        # Which way the image axes point is settled against our raster, whose layout the tests fix.
        def flipped(x, f):
            axes = [a for a, on in zip((1, 0), f) if on]
            return np.flip(x, axis=axes) if axes else x
        r, t = lum(raster), lum(traced[..., :3])
        best = min(((fx, fy) for fx in (0, 1) for fy in (0, 1)),
                   key=lambda f: np.abs(flipped(m, f) - r)[~flipped(seen, f)].mean())
        orient = lambda x: flipped(x, best)
        m, half_a, half_b, seen = orient(m), lum(orient(h1)), lum(orient(h2)), orient(seen)
        mask = (r > 0.05 * r.max()) & ~seen
        # Mitsuba's own noise: the halves' difference over 2, as a relative figure.
        noise = (np.abs(half_a - half_b) / 2 / np.maximum(m, 1e-9))[mask].mean()
        print(f"\n== {name} ({kind}): {note}")
        print(f"   {int(mask.sum())} lit pixels (raster above 5% of its peak, minus {int(seen.sum())} where Mitsuba sees its emitter), flips {best}, mitsuba noise {noise:.4f} of the value per pixel")
        for label, x in (("raster", r), ("tracer", t)):
            s = stats(x, m, mask)
            print(f"   {label:7s} vs mitsuba: pixel mean {s['pixel'][0]:.4f} max {s['pixel'][1]:.3f} | 8x8 block mean {s['block8'][0]:.4f} max {s['block8'][1]:.4f} | sum ratio {s['bias']:+.4f}")
        s = stats(t, r, mask)
        print(f"   tracer vs raster : pixel mean {s['pixel'][0]:.4f} max {s['pixel'][1]:.3f} | 8x8 block mean {s['block8'][0]:.4f} max {s['block8'][1]:.4f} | sum ratio {s['bias']:+.4f}")
        if name in ("ggx-sun", "spec-sphere"):
            # Mitsuba's roughplastic and roughconductor are single scatter; OpenPBR adds the compensation.
            c = ggx_compensation(0.25, 1.0, 0.9 if name == "ggx-sun" else 0.04)
            print(f"   OpenPBR's multiple-scatter compensation at n.v 1, alpha 0.25 (quadrature of the GGX albedo): x{c:.4f}; sum ratio / that = {(1 + stats(t, m, mask)['bias']) / c - 1:+.4f}")
        print(f"   centre pixel nits: raster {r[H//2, W//2]:.3f} tracer {t[H//2, W//2]:.3f} mitsuba {m[H//2, W//2]:.3f}")


main()
