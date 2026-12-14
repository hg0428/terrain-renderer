//! Fails (exit 1) when the workspace breaks the layering rules:
//!
//! 1. A crate depends only on crates at its own level or below (architecture §2).
//!    Crates beside the levels (lab, tools, integrations) may depend on any level; nothing in the
//!    levels may depend on them.
//! 2. Level 0 crates have no GPU dependency, except `shaders` (architecture §2).
//! 3. Only `gpu` reaches wgpu (crates/gpu/README.md), directly or through any third-party crate. A
//!    dependency on `gpu` is the sanctioned path and is not followed further. This covers the lab
//!    too, with the exceptions listed in `WGPU_EXCEPTIONS`.
//! 4. Only host integrations (`integrations/`) and the `WGPU_EXCEPTIONS` may enable `gpu`'s
//!    `interop` feature, directly or through a feature of their own: it re-exports wgpu, so for
//!    anyone else it would undo rule 3.
//!
//! Run: `cargo run -p check-layers` from `renderer/`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::process::{Command, ExitCode};

use serde_json::Value;

/// Levels of the crates under `crates/` (architecture §2). Planned crates are listed so the
/// table only needs to change when the architecture does.
const LEVELS: &[(&str, u32)] = &[
    ("host", 0),
    ("precision", 0),
    ("determinism", 0),
    ("lod", 0),
    ("provider", 0),
    ("cluster-bake", 0),
    ("bsdf", 0),
    ("query", 0),
    ("shaders", 0),
    ("gpu", 1),
    ("graph", 2),
    ("gpu-scene", 2),
    ("pipeline", 2),
    ("render-core", 3),
    ("material", 3),
    ("lighting", 3),
    ("cull", 3),
    ("trace", 3),
    ("mesh", 4),
    ("terrain", 4),
    ("snow", 4),
    ("layers", 4),
    ("sky", 4),
    ("clouds", 4),
    ("ocean", 4),
    ("voxel", 4),
    ("skinning", 4),
    ("particles", 4),
    ("post", 4),
    ("upscale", 4),
    ("sensors", 4),
    ("fieldviz", 4),
];

/// Level-0 crates allowed a GPU dependency (rule 2).
const LEVEL0_GPU_ALLOWED: &[&str] = &["shaders"];

/// Third-party crates that are wgpu.
const WGPU_FAMILY: &[&str] = &["wgpu", "wgpu-core", "wgpu-hal", "wgpu-types", "naga"];

/// Workspace crates allowed to reach wgpu without going through `gpu`, and why.
const WGPU_EXCEPTIONS: &[(&str, &str)] = &[
    ("gpu", "the seam itself"),
    ("bindless-spike", "a spike that measures wgpu binding arrays directly (lab/bindless-spike)"),
    ("timing-spike", "a spike that tests wgpu timestamp queries against calibrated Metal clocks (lab/timing-spike)"),
    ("rayquery-spike", "a spike that measures wgpu ray queries and adapter limits directly (lab/rayquery-spike)"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Level(u32),
    /// Lab, tools, integrations: may depend on anything; nothing in the levels depends on them.
    Beside,
}

#[derive(Debug, Default)]
struct Graph {
    /// Workspace package name -> path relative to the workspace root.
    members: BTreeMap<String, String>,
    /// Package id -> package name, for every package in the resolve graph.
    names: BTreeMap<String, String>,
    /// Workspace package name -> its id.
    member_ids: BTreeMap<String, String>,
    /// Package id -> (dependency id, is a dev-only edge).
    edges: BTreeMap<String, Vec<(String, bool)>>,
    /// Workspace packages that can turn on `gpu/interop`.
    interop: BTreeSet<String>,
}

fn place(name: &str, path: &str) -> Result<Place, String> {
    if path.starts_with("crates/") {
        LEVELS
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, l)| Place::Level(*l))
            .ok_or_else(|| format!("{name} ({path}) has no level: add it to architecture §4 and to LEVELS in tools/check-layers"))
    } else if path.starts_with("apps/") {
        Ok(Place::Level(5))
    } else if path.starts_with("lab/") || path.starts_with("tools/") || path.starts_with("integrations/") {
        Ok(Place::Beside)
    } else {
        Err(format!("{name} ({path}) is outside crates/, apps/, lab/, tools/ and integrations/: place it"))
    }
}

/// All rule violations, sorted.
fn check(g: &Graph) -> Vec<String> {
    let mut out = BTreeSet::new();
    let member_by_id: BTreeMap<&str, &str> = g.member_ids.iter().map(|(n, id)| (id.as_str(), n.as_str())).collect();
    let mut places = BTreeMap::new();
    for (name, path) in &g.members {
        match place(name, path) {
            Ok(p) => {
                places.insert(name.as_str(), p);
            }
            Err(e) => {
                out.insert(e);
            }
        }
    }

    for (name, id) in &g.member_ids {
        let Some(&here) = places.get(name.as_str()) else { continue };

        // Rule 1: direct workspace dependencies (every kind, dev included).
        for (dep, _) in g.edges.get(id).into_iter().flatten() {
            let Some(&dep_name) = member_by_id.get(dep.as_str()) else { continue };
            let Some(&there) = places.get(dep_name) else { continue };
            match (here, there) {
                (Place::Level(a), Place::Level(b)) if b > a => {
                    out.insert(format!("{name} (level {a}) depends on {dep_name} (level {b}): a crate depends only on its own level or below"));
                }
                (Place::Level(a), Place::Beside) => {
                    out.insert(format!("{name} (level {a}) depends on {dep_name}, which is beside the levels"));
                }
                _ => {}
            }
        }

        // Rules 2 and 3: what the crate reaches without passing through `gpu`. The crate's own
        // dev-dependencies count (its tests use them); its dependencies' dev-dependencies don't.
        let reached = reach(g, id);
        let wgpu: Vec<&str> = reached.iter().map(|r| g.names[r].as_str()).filter(|n| WGPU_FAMILY.contains(n)).collect();
        let allowed = WGPU_EXCEPTIONS.iter().any(|(n, _)| n == name);
        if !wgpu.is_empty() && !allowed {
            out.insert(format!("{name} reaches {} without going through gpu (see crates/gpu/README.md)", wgpu.join(", ")));
        }
        // Rule 4.
        let integration = g.members[name].starts_with("integrations/");
        if g.interop.contains(name) && !integration && !allowed {
            out.insert(format!("{name} enables gpu's interop feature, which exposes wgpu; only integrations/ crates may (see crates/gpu/README.md)"));
        }
        if here == Place::Level(0) && !LEVEL0_GPU_ALLOWED.contains(&name.as_str()) {
            let gpu_dep = reached.iter().any(|r| member_by_id.get(r.as_str()) == Some(&"gpu"));
            if gpu_dep || !wgpu.is_empty() {
                out.insert(format!("{name} is level 0 and depends on the GPU (architecture §2)"));
            }
        }
    }
    out.into_iter().collect()
}

/// Package ids reachable from `root`, not expanding through `gpu`.
fn reach(g: &Graph, root: &str) -> BTreeSet<String> {
    let gpu_id = g.member_ids.get("gpu");
    let mut seen = BTreeSet::new();
    let mut queue: VecDeque<(String, bool)> = VecDeque::from([(root.to_string(), true)]);
    while let Some((id, is_root)) = queue.pop_front() {
        for (dep, dev_only) in g.edges.get(&id).into_iter().flatten() {
            if *dev_only && !is_root {
                continue;
            }
            if seen.insert(dep.clone()) && Some(dep) != gpu_id {
                queue.push_back((dep.clone(), false));
            }
        }
    }
    seen
}

fn load() -> Result<Graph, String> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
        .args(["metadata", "--format-version", "1", "--manifest-path"])
        .arg(root.join("Cargo.toml"))
        .output()
        .map_err(|e| format!("running cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!("cargo metadata failed: {}", String::from_utf8_lossy(&output.stderr)));
    }
    let m: Value = serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())?;
    let ws_root = m["workspace_root"].as_str().ok_or("no workspace_root")?.to_string();
    let members: BTreeSet<&str> = m["workspace_members"].as_array().ok_or("no members")?.iter().filter_map(Value::as_str).collect();
    let mut g = Graph::default();
    for p in m["packages"].as_array().ok_or("no packages")? {
        let (id, name) = (p["id"].as_str().unwrap_or_default(), p["name"].as_str().unwrap_or_default());
        g.names.insert(id.into(), name.into());
        if members.contains(id) {
            let manifest = p["manifest_path"].as_str().unwrap_or_default();
            let rel = manifest.strip_prefix(&ws_root).unwrap_or(manifest).trim_start_matches('/').trim_end_matches("/Cargo.toml");
            g.members.insert(name.into(), rel.into());
            g.member_ids.insert(name.into(), id.into());
            let direct = p["dependencies"].as_array().into_iter().flatten().any(|d| {
                d["name"].as_str() == Some("gpu") && d["features"].as_array().into_iter().flatten().any(|f| f.as_str() == Some("interop"))
            });
            let via_feature = p["features"].as_object().into_iter().flatten().any(|(_, enables)| {
                enables.as_array().into_iter().flatten().any(|f| matches!(f.as_str(), Some("gpu/interop" | "gpu?/interop")))
            });
            if direct || via_feature {
                g.interop.insert(name.into());
            }
        }
    }
    for node in m["resolve"]["nodes"].as_array().ok_or("no resolve graph")? {
        let id = node["id"].as_str().unwrap_or_default().to_string();
        let deps = node["deps"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|d| {
                let dev_only = d["dep_kinds"].as_array().into_iter().flatten().all(|k| k["kind"].as_str() == Some("dev"));
                (d["pkg"].as_str().unwrap_or_default().to_string(), dev_only)
            })
            .collect();
        g.edges.insert(id, deps);
    }
    Ok(g)
}

fn main() -> ExitCode {
    let g = match load() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("check-layers: {e}");
            return ExitCode::FAILURE;
        }
    };
    let violations = check(&g);
    if violations.is_empty() {
        let interop: Vec<&str> = g.interop.iter().map(String::as_str).collect();
        println!(
            "check-layers: {} workspace crates, all within the rules; gpu/interop enabled by: {}",
            g.members.len(),
            if interop.is_empty() { "none".to_string() } else { interop.join(", ") }
        );
        ExitCode::SUCCESS
    } else {
        for v in &violations {
            eprintln!("check-layers: {v}");
        }
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a graph: members are (name, path); edges are (from, to, dev_only); names that
    /// aren't members are third-party.
    fn graph(members: &[(&str, &str)], edges: &[(&str, &str, bool)]) -> Graph {
        let mut g = Graph::default();
        for (n, p) in members {
            g.members.insert(n.to_string(), p.to_string());
            g.member_ids.insert(n.to_string(), format!("id:{n}"));
        }
        for (a, b, dev) in edges {
            for n in [a, b] {
                g.names.insert(format!("id:{n}"), n.to_string());
            }
            g.edges.entry(format!("id:{a}")).or_default().push((format!("id:{b}"), *dev));
        }
        for (n, _) in members {
            g.names.insert(format!("id:{n}"), n.to_string());
        }
        g
    }

    #[test]
    fn clean_stack_passes() {
        let g = graph(
            &[("gpu", "crates/gpu"), ("graph", "crates/graph"), ("lod", "crates/lod"), ("first-light", "lab/first-light")],
            &[("gpu", "wgpu", false), ("wgpu", "naga", false), ("graph", "gpu", false), ("graph", "lod", false), ("first-light", "gpu", false)],
        );
        assert_eq!(check(&g), Vec::<String>::new());
    }

    #[test]
    fn upward_and_beside_dependencies_fail() {
        let g = graph(
            &[("gpu", "crates/gpu"), ("render-core", "crates/render-core"), ("first-light", "lab/first-light")],
            &[("gpu", "render-core", false), ("render-core", "first-light", true)],
        );
        let v = check(&g);
        assert!(v.iter().any(|m| m.starts_with("gpu (level 1) depends on render-core (level 3)")), "{v:?}");
        assert!(v.iter().any(|m| m.starts_with("render-core (level 3) depends on first-light")), "{v:?}");
    }

    #[test]
    fn wgpu_through_a_third_party_crate_is_caught() {
        let g = graph(&[("gpu", "crates/gpu"), ("post", "crates/post")], &[("post", "egui-wgpu", false), ("egui-wgpu", "wgpu", false)]);
        assert_eq!(check(&g), vec!["post reaches wgpu without going through gpu (see crates/gpu/README.md)".to_string()]);
    }

    #[test]
    fn own_dev_dependencies_count_but_not_those_of_dependencies() {
        let g = graph(
            &[("gpu", "crates/gpu"), ("first-light", "lab/first-light")],
            &[("first-light", "wgpu", true), ("first-light", "helper", false), ("helper", "wgpu", true)],
        );
        assert_eq!(check(&g), vec!["first-light reaches wgpu without going through gpu (see crates/gpu/README.md)".to_string()]);
        let g = graph(&[("gpu", "crates/gpu"), ("first-light", "lab/first-light")], &[("first-light", "helper", false), ("helper", "wgpu", true)]);
        assert!(check(&g).is_empty());
    }

    #[test]
    fn level0_may_not_touch_the_gpu_except_shaders() {
        let g = graph(
            &[("gpu", "crates/gpu"), ("lod", "crates/lod"), ("shaders", "crates/shaders")],
            &[("lod", "gpu", false), ("shaders", "gpu", false)],
        );
        let v = check(&g);
        assert!(v.contains(&"lod is level 0 and depends on the GPU (architecture §2)".to_string()), "{v:?}");
        assert!(!v.iter().any(|m| m.starts_with("shaders is level 0")), "{v:?}");
    }

    #[test]
    fn interop_is_for_integrations_only() {
        let mut g = graph(
            &[
                ("gpu", "crates/gpu"),
                ("terrain", "crates/terrain"),
                ("first-light", "lab/first-light"),
                ("bevy-bridge", "integrations/bevy-bridge"),
            ],
            &[("terrain", "gpu", false), ("first-light", "gpu", false), ("bevy-bridge", "gpu", false)],
        );
        g.interop.extend(["terrain", "first-light", "bevy-bridge", "gpu"].map(String::from));
        assert_eq!(
            check(&g),
            vec![
                "first-light enables gpu's interop feature, which exposes wgpu; only integrations/ crates may (see crates/gpu/README.md)".to_string(),
                "terrain enables gpu's interop feature, which exposes wgpu; only integrations/ crates may (see crates/gpu/README.md)".to_string(),
            ]
        );
    }

    #[test]
    fn unknown_crates_must_be_placed() {
        let g = graph(&[("mystery", "crates/mystery"), ("odd", "elsewhere/odd")], &[]);
        let v = check(&g);
        assert_eq!(v.len(), 2, "{v:?}");
    }
}
