# 0011: Atmospheres: owned by lighting, one per view, applied per pixel

- **Status:** accepted, 2026-12-11; being built (see "State" below). Extends 0009 and 0010 (lighting's group 2).
- **Scope:** a planet's air as the renderer sees it: who owns it, how it reaches lit surfaces (sunlight through the air), how sky and aerial-perspective features read it, and what a light's illuminance means when there is air between it and the surface.

## Context

Planets are the renderer's main subject. Sunlight reaching the ground has crossed the atmosphere: it is reddened at low sun and cut off past the terminator. The sky is the atmosphere's in-scattering, and so is the haze over distant terrain. `shaders::atmosphere` holds the medium and the physics (a port of Bevy's atmosphere after Hillaire 2020 and Bruneton 2017, with the deviations listed in its header). What was missing was the renderer's side:
- who owns an atmosphere;
- where its tables live;
- how a pass finds the atmosphere for the pixel it shades;
- what a light's illuminance is measured against.

## Decision

### 1. Lighting owns atmospheres and their two global tables

- `AtmosphereDesc { space, medium }`: the medium (`shaders::atmosphere::Atmosphere`) around the origin of the planet's space. Atmospheres are created, changed and removed through the `LightQueue`. There are at most 4 (`MAX_ATMOSPHERES`).
- **Tables baked by lighting** when an atmosphere is created or changed: transmittance (256×64) and multiple scattering (32×32), both Rgba16Float, one layer per atmosphere.
  - Lighting owns them because lit passes need transmittance.
  - Owning the multiple-scattering table too means a sky capture into an environment probe can run inside lighting, with no cross-feature ordering. Two features importing the same texture are now one graph resource, but phase and registration order would still decide which runs first.
- **Owned by the level-4 sky feature:** the view-dependent tables (sky view, aerial-perspective froxels), the background, the sun disc and aerial perspective. It reads everything else from group 2.

### 2. Group 2 grows to eight entries (layout version 2)

- Binding 5: transmittance tables.
- Binding 6: `Atmospheres { params: array<Atmosphere, 4>, views: array<AtmosphereView> }`.
- Binding 7 (new): multiple-scattering tables.

Version 2 had not shipped to any consumer outside this repository, so it grows in place. `mesh` and `terrain` fill it through `LightingFrame::bindings()`.

### 3. One atmosphere per view, with the camera's place computed in f64

- A view uses the atmosphere set by `set_view_atmosphere`, or the default.
- Each frame lighting writes the view's `AtmosphereView`:
  - `up`: planet centre → camera, render axes;
  - `r`: the camera's distance from the centre;
  - `h`: its altitude, computed in f64 so it stays exact at metre scale 6,400 km from the centre.
- A shaded point at render position p (the camera at the origin) gets its altitude without cancellation:
  - r_p − r = (2 r (up·p) + |p|²) / (r_p + r)
  - h_p = h + (r_p − r)
- **One per view is a limit.** A scene showing two planets with air uses one view per planet, or accepts that only one has transmittance. Per-object atmospheres would need geometry to say which planet it belongs to; that's for when a scene needs it.

### 4. What a light's illuminance means

- `Illuminance::Intensity` (a body's candela) is the body's own. It reaches the view through space (inverse square) and then through the view's atmosphere. Its record carries `LIGHT_TRANSMITTED`, and lit passes multiply it by the transmittance at each shaded point along the direction to the light. Past the terminator the planet hides the sun, softened over the sun's angular radius.
- `Illuminance::Lux` is as received, already through any air. It is never attenuated. A studio key light, or a sun measured on the ground, keeps its value.
- `DirectionalLight` gained no field. A light's meaning follows from how its brightness is given, and existing code keeps its behaviour.

## State (2026-12-11)

**Built:**
- the registry;
- per-view `AtmosphereView`;
- the parameters upload;
- the tables (allocated);
- the eight-entry group 2;
- the record flag;
- the WGSL structs.

**Being built, by a subagent with CPU-referenced tests:**
- the table bakes (`lighting::atmosphere_bake`);
- the lookups and the shared ray-march (`lighting::atmosphere`).

**After those:**
- per-pixel sun transmittance in `light_surface`;
- the sky feature (sky-view table, background, sun disc, aerial perspective);
- `Radiance::Atmosphere` (the sky captured into the view's environment probe, re-baked as the sun moves, time-sliced).
