# dielectric-albedo-fit

Question: MaterialX's directional albedo for a dielectric GGX lobe is F0 A + F90 B (Schlick's shape), but the
BSDF evaluates the exact dielectric Fresnel. How far apart are they, and can a cheap closed form follow the
exact one?

Answer (2026-12-14, by half-vector quadrature, indices 1.1 to 2.5, alpha 0.01 to 1, n.v 0.05 to 1): the Schlick
form is 2 % high at n.v 1 and up to 20 % low at 60 degrees for a smooth surface (index 1.5, alpha 0.04); mean
6.8 % and worst 24 % for indices 1.33 and up. The exact-Fresnel albedo equals the Fresnel-free albedo A + B
times the exact Fresnel at one effective angle that depends on n.v and alpha only (within 0.01 across indices).
`fit.py` fits that angle as n.v + sqrt(alpha) g1 + alpha g2 + alpha^1.5 g3 with cubic polynomials g_k in n.v
by Levenberg-Marquardt on the albedo's relative error; the 12 coefficients are in
`crates/shaders/wesl/pbr/microfacet.wesl` (`mx_dielectric_fresnel_angle`) and its Rust mirror. Result: mean 1.6 %,
worst 9.7 % for indices 1.33 and up (4.6 % worst for n.v 0.2 and up). `e1_fit.py` tried to refit A + B, whose
own error reaches 8 % at near-mirror roughness and grazing views: it did not beat MaterialX's (worst 9.6 %).

Run (numpy only): `python3 sample.py` (writes `ceff.pkl`, a few minutes), `python3 fit.py` (prints the
coefficients), `python3 e1_data.py && python3 e1_fit.py`. `albedo.py` holds the quadrature and MaterialX's fit.
