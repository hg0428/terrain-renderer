// The shading contract (decisions 0008, 0009): what geometry gives a material, what a material
// gives lighting, and what lighting returns. Mirrored in Rust by `shaders::surface`.
//
// Units: metres, radians, nits (cd/m²) for emission. Positions are in render space (camera at
// the origin, world-frame axes; decision 0004). OpenPBR's lengths default to centimetres; ours
// are metres, and importers convert.

// ---- Values with their screen-space derivatives -------------------------------------------

// A value and its change per pixel step in x and y.
struct Dual2 { v: vec2f, dx: vec2f, dy: vec2f }
struct Dual3 { v: vec3f, dx: vec3f, dy: vec3f }

fn dual2(v: vec2f, dx: vec2f, dy: vec2f) -> Dual2 { return Dual2(v, dx, dy); }
fn dual3(v: vec3f, dx: vec3f, dy: vec3f) -> Dual3 { return Dual3(v, dx, dy); }
// A constant: no change across the screen.
fn dual2_const(v: vec2f) -> Dual2 { return Dual2(v, vec2f(0.0), vec2f(0.0)); }
fn dual3_const(v: vec3f) -> Dual3 { return Dual3(v, vec3f(0.0), vec3f(0.0)); }

fn dual2_scale(a: Dual2, s: f32) -> Dual2 { return Dual2(a.v * s, a.dx * s, a.dy * s); }
fn dual2_scale2(a: Dual2, s: vec2f) -> Dual2 { return Dual2(a.v * s, a.dx * s, a.dy * s); }
fn dual2_add(a: Dual2, b: Dual2) -> Dual2 { return Dual2(a.v + b.v, a.dx + b.dx, a.dy + b.dy); }
fn dual2_offset(a: Dual2, o: vec2f) -> Dual2 { return Dual2(a.v + o, a.dx, a.dy); }
// m · a + o: rotation, scale and shear of texture coordinates, derivatives transformed alike.
fn dual2_affine(a: Dual2, m: mat2x2f, o: vec2f) -> Dual2 { return Dual2(m * a.v + o, m * a.dx, m * a.dy); }

fn dual3_scale(a: Dual3, s: f32) -> Dual3 { return Dual3(a.v * s, a.dx * s, a.dy * s); }
fn dual3_add(a: Dual3, b: Dual3) -> Dual3 { return Dual3(a.v + b.v, a.dx + b.dx, a.dy + b.dy); }
fn dual3_offset(a: Dual3, o: vec3f) -> Dual3 { return Dual3(a.v + o, a.dx, a.dy); }
fn dual3_transform(a: Dual3, m: mat3x3f) -> Dual3 { return Dual3(m * a.v, m * a.dx, m * a.dy); }
// Projections of a position onto the axis planes, for triplanar mapping: x → (y, z),
// y → (z, x), z → (x, y), each right-handed.
fn dual3_yz(a: Dual3) -> Dual2 { return Dual2(a.v.yz, a.dx.yz, a.dy.yz); }
fn dual3_zx(a: Dual3) -> Dual2 { return Dual2(a.v.zx, a.dx.zx, a.dy.zx); }
fn dual3_xy(a: Dual3) -> Dual2 { return Dual2(a.v.xy, a.dx.xy, a.dy.xy); }

// The size of a pixel's footprint on the surface, metres: the larger axis of the
// parallelogram spanned by the position's screen derivatives.
fn dual3_footprint(p: Dual3) -> f32 { return max(length(p.dx), length(p.dy)); }

// ---- What geometry gives a material --------------------------------------------------------

struct SurfaceInput {
    position: Dual3,      // render space, metres
    normal: vec3f,        // interpolated vertex or geometric normal, render axes, unit, facing the viewer's side as authored
    tangent: vec4f,       // xyz in render axes, w = bitangent sign; derived when the mesh has none
    uv0: Dual2,
    uv1: Dual2,
    color: vec4f,         // vertex colour, or 1
    front_facing: bool,
    footprint: f32,       // dual3_footprint(position), metres
    view_dir: vec3f,      // unit, from the point toward the camera
    instance: u32,
    material: u32,        // the material's slot in its shading model's parameter table
    primitive: u32,       // triangle or patch id
}

// ---- What a material gives lighting: the OpenPBR layer stack --------------------------------

struct Geometry {
    position: vec3f,          // render space
    normal: vec3f,            // shading normal (after normal maps), unit
    tangent: vec3f,           // shading tangent, unit, orthogonal to `normal`
    geometric_normal: vec3f,  // the true surface normal, unit, toward the viewer's side
    coat_normal: vec3f,       // the coat's own shading normal
    opacity: f32,             // geometry_opacity: 0 = absent, 1 = solid
    thin_walled: bool,        // geometry_thin_walled
}

struct BaseSlab {
    weight: f32,              // base_weight
    color: vec3f,             // base_color
    metalness: f32,           // base_metalness
    diffuse_roughness: f32,   // base_diffuse_roughness (energy-preserving Oren–Nayar)
    porosity: f32,            // fraction of pore volume a wet film can fill (0 = sealed); drives darkening when wet
    specular_weight: f32,     // modulates the effective IOR, as in OpenPBR
    specular_color: vec3f,
    specular_roughness: f32,
    specular_anisotropy: f32, // specular_roughness_anisotropy
    specular_ior: f32,
    transmission_weight: f32,
    transmission_color: vec3f,
    transmission_depth: f32,  // metres (OpenPBR: centimetres by default)
    transmission_scatter: vec3f,
    transmission_scatter_anisotropy: f32,
    transmission_dispersion_scale: f32,
    transmission_dispersion_abbe: f32,
    subsurface_weight: f32,
    subsurface_color: vec3f,
    subsurface_radius: f32,   // metres (OpenPBR: centimetres by default)
    subsurface_radius_scale: vec3f,
    subsurface_scatter_anisotropy: f32,
}

struct ThinFilm {
    weight: f32,
    thickness: f32,           // micrometres, as in OpenPBR
    ior: f32,
}

struct Coat {
    weight: f32,
    color: vec3f,             // absorption tint
    roughness: f32,
    anisotropy: f32,
    ior: f32,
    darkening: f32,
}

// Weather and growth (materials.md), on top of any surface.
const ENV_NONE: u32 = 0u;
const ENV_WET: u32 = 1u;     // thin absorbing dielectric film (IOR 1.33)
const ENV_SNOW: u32 = 2u;    // scattering slab
const ENV_FROST: u32 = 3u;   // thin rough scattering layer
const ENV_DUST: u32 = 4u;    // diffuse or fuzz-like deposit
const ENV_MOSS: u32 = 5u;    // fuzz plus diffuse with its own albedo

struct EnvLayer {
    kind: u32,
    coverage: f32,            // horizontal fraction 0..1 of the footprint covered (not opacity); independent across layers
    color: vec3f,             // snow: optically deep volume albedo; films (later): absorption tint
    roughness: f32,           // snow: air/ice interface roughness
    ior: f32,                 // snow: air/ice interface IOR (about 1.31)
    thickness: f32,           // metres, converted to optical depth (not geometric displacement); required positive with coverage
    normal: vec3f,            // snow surface normal; squared length <= 1e-12 (including zero) inherits the geometry normal
    volume_normal: vec3f,     // transport-filtered normal, zero inherits the interface normal
    scattering: f32,          // snow: transport scattering coefficient, m^-1
    interface_facets: array<vec4f, 4>, // each xyz is normal times specular-area fraction, w is roughness; areas sum to at most 1
    grain_coverage: vec4f,    // per-face fraction of the footprint whose diffuse response uses that grain normal
    grain_forward: f32,      // signed spatial variation of the directional volume response
    forward: f32,             // snow: energy-neutral first-order forward redistribution strength, 0..1
}

struct Fuzz {
    weight: f32,
    color: vec3f,
    roughness: f32,
}

struct SampleIds {
    material: u32,
    semantic: u32,            // the host's class id
    instance: u32,
}

// Which layers are present (uniform branches skip the rest; materials.md).
const PROFILE_COAT: u32 = 1u;
const PROFILE_FUZZ: u32 = 2u;
const PROFILE_THIN_FILM: u32 = 4u;
const PROFILE_TRANSMISSION: u32 = 8u;
const PROFILE_SUBSURFACE: u32 = 16u;
const PROFILE_ENV: u32 = 32u;
const PROFILE_ANISOTROPY: u32 = 64u;

struct SurfaceSample {
    geom: Geometry,
    base: BaseSlab,
    thin_film: ThinFilm,
    coat: Coat,
    env0: EnvLayer,          // lower environment layer (nearer the base)
    env1: EnvLayer,          // upper environment layer
    fuzz: Fuzz,
    emission: vec3f,          // nits, under coat and fuzz
    ids: SampleIds,
    profile: u32,
}

// OpenPBR v1.1.2's defaults (reference/open_pbr_surface.mtlx), with no optional layer present,
// at a given geometry.
fn surface_default(position: vec3f, normal: vec3f, tangent: vec3f) -> SurfaceSample {
    var s: SurfaceSample;
    s.geom = Geometry(position, normal, tangent, normal, normal, 1.0, false);
    s.base = BaseSlab(
        1.0, vec3f(0.8), 0.0, 0.0, 0.0,
        1.0, vec3f(1.0), 0.3, 0.0, 1.5,
        0.0, vec3f(1.0), 0.0, vec3f(0.0), 0.0, 0.0, 20.0,
        0.0, vec3f(0.8), 0.01, vec3f(1.0, 0.5, 0.25), 0.0,
    );
    s.thin_film = ThinFilm(0.0, 0.5, 1.4);
    s.coat = Coat(0.0, vec3f(1.0), 0.0, 0.0, 1.6, 1.0);
    s.env0 = EnvLayer(ENV_NONE, 0.0, vec3f(1.0), 0.0, 1.33, 0.0, vec3f(0.0), vec3f(0.0), 300.0, array<vec4f, 4>(), vec4f(0.0), 0.0, 0.0);
    s.env1 = s.env0;
    s.fuzz = Fuzz(0.0, vec3f(1.0), 0.5);
    s.emission = vec3f(0.0);
    s.ids = SampleIds(0u, 0u, 0u);
    s.profile = 0u;
    return s;
}

// ---- What lighting returns -----------------------------------------------------------------

// Outgoing radiance toward the viewer, in nits, before the view's pre-exposure. Diffuse and
// specular stay apart until composited (subsurface blurs diffuse only).
struct LitSample {
    diffuse: vec3f,
    specular: vec3f,
    emission: vec3f,
    transmission: vec3f,
}

fn lit_total(l: LitSample) -> vec3f { return l.diffuse + l.specular + l.emission + l.transmission; }

// ---- Where a shadow lookup or ray leaves a faceted surface ---------------------------------

// The shadow terminator lift (Hanika, "Hacking the shadow terminator", Ray Tracing Gems II,
// 2021): a point `p` on a flat triangle moved by `lift` = Σ wᵢ ((cᵢ − p)·nᵢ) nᵢ, which places it
// on the blend of its corners' tangent planes, the smooth surface the vertex normals describe.
// Without it a coarse mesh's facets shadow each other along the terminator while the smooth
// shading normal still faces the light. Only outward along the flat normal `ng`: concave
// regions keep the flat position. Hanika clamps each corner's term (as the path tracer's
// `terminator_origin` does); this clamps their sum, so a rasterizer can form `lift` from
// interpolated per-vertex values (dᵢ = cᵢ·nᵢ: lift = Σ wᵢ dᵢ nᵢ − (Σ wᵢ nᵢ nᵢᵀ) p). The two
// differ only where corners disagree (saddles); the difference against the tracer is the cost
// of this approximation.
fn terminator_lifted(p: vec3f, lift: vec3f, ng: vec3f) -> vec3f {
    return p + select(vec3f(0.0), lift, dot(lift, ng) > 0.0);
}

// `lift` from the interpolated per-vertex terms a raster surface carries: `d` = Σ wᵢ dᵢ nᵢ, and
// Σ wᵢ nᵢ nᵢᵀ as its diagonal and its xy, xz, yz entries.
fn terminator_lift_interpolated(p: vec3f, d: vec3f, nn_diag: vec3f, nn_off: vec3f) -> vec3f {
    let np = vec3f(
        nn_diag.x * p.x + nn_off.x * p.y + nn_off.y * p.z,
        nn_off.x * p.x + nn_diag.y * p.y + nn_off.z * p.z,
        nn_off.y * p.x + nn_off.z * p.y + nn_diag.z * p.z,
    );
    return d - np;
}
