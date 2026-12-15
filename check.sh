#!/bin/sh
# The one check for the renderer: build, layering, tests, reference captures.
# Run from anywhere: renderer/check.sh
# Needs a GPU (only Metal on Apple silicon is tested). A CI job would run exactly this.
#
#   ./check.sh            everything
#   ./check.sh --no-shots skip the captures
set -eu
cd "$(dirname "$0")"

shots=1
for arg in "$@"; do
    case "$arg" in
        --no-shots) shots=0 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

step() { printf '\n== %s\n' "$1"; }

step "build (all targets)"
cargo build --workspace --all-targets

step "crate layering and the wgpu seam"
cargo run -q -p check-layers

step "tests"
# Every test binary runs even if an earlier one fails, so one run shows all failures.
cargo test --workspace --no-fail-fast

if [ "$shots" -eq 0 ]; then
    echo
    echo "check passed (captures skipped)"
    exit 0
fi

out=target/check
mkdir -p "$out"

step "terrain seam precision and grazing-light coverage"
cargo run -q --release -p precision-spike -- --terrain-seams

step "indexed geometry parity and packed shading frame"
cargo run -q --release -p precision-spike -- --geometry-check

step "capture: material fixtures"
cargo run -q --release -p explorer --bin explorer -- \
    --shot "$out/material-sandbox.png" --width 1920 --height 1080

terrain=target/regional-elevation/rosengarten-terrain
view=apps/explorer/scenes/summit-panorama.json
if [ -d "$terrain" ]; then
    step "capture: snow panorama, summit view"
    cargo run -q --release -p explorer --bin explorer -- \
        --terrain "$terrain" --terrain-view "$view" \
        --width 1920 --height 1080 --terrain-replay --pass-times --shot "$out/snow-panorama.png"
    for mib in 12 6; do
        step "summit return under pressure ($mib MiB)"
        target/release/explorer --terrain "$terrain" --terrain-view "$view" \
            --width 1920 --height 1080 --terrain-replay --mesh-mib "$mib" \
            --shot "$out/pressure-$mib.png"
    done
    step "untuned summit view and sun"
    target/release/explorer --terrain "$terrain" --terrain-view apps/explorer/scenes/summit-holdout.json \
        --width 1920 --height 1080 --terrain-replay --shot "$out/holdout.png"
    step "summit reference and measurements"
    cargo run -q --release -p explorer --bin compare-captures -- --photo \
        reference-images/snow-covered-alpine-ridge-panorama.png "$out/snow-panorama.png" \
        apps/explorer/scenes/summit-regions.json "$out/summit-sheet.png" > "$out/summit-measures.json"
    step "frame budget: every frame after startup within 25 ms (40 fps), CPU and GPU"
    rm -f "$out/gate-slow.txt"
    if ! python3 - "$out/snow-panorama.capture.json" "$out/pressure-12.capture.json" "$out/pressure-6.capture.json" "$out/holdout.capture.json" <<'PY'
import json, sys
slow_runs = []
# Regression bounds for this specific cooked view and grid. These check lost
# coverage and settled detail independently from the renderer's 2 px goal.
for path in sys.argv[1:]:
    capture = json.load(open(path))
    timing = capture["timing"]
    mib = capture["terrain"]["settings"]["mesh_budget_bytes"] >> 20
    min_patches, max_error = {24: (700, 11), 12: (450, 18), 6: (130, 82)}[mib]
    evidence = timing["evidence"]
    rows = evidence["frames"]
    if len(rows) != timing["gpu"]["total_ms"]["samples"] or any(
            r["frame"] != i or r["gpu_ms"] is None for i, r in enumerate(rows, 1)):
        sys.exit(f"{path} incomplete frame timing")
    if not evidence["diagnostic_passes"]:
        sys.exit(f"{path} missing pass timing")
    pending = 0
    terrain = [r["terrain"] for r in rows]
    for i, t in enumerate(terrain, 1):
        pending += t["reads"] - t["completed_reads"] - t["failures"]
        if pending != t["pending_pages"] or bool(t["completed_reads"]) != (t["max_read_frames"] is not None):
            sys.exit(f"{path} page read accounting mismatch at frame {i}")
    evictions = sum(t["mesh_evictions"] for t in terrain)
    staged = sum(t["staged_meshes"] for t in terrain)
    if terrain[-1]["resident"] != 6 + staged - evictions:
        sys.exit(f"{path} terrain mesh accounting mismatch")
    latency = max(t["max_read_frames"] or 0 for t in terrain)
    print(f"{path} maximum CPU page latency {latency} frames, {evictions} mesh evictions")
    for phase in ("return", "recovery"):
        hold = [r["terrain"] for r in rows if r["phase"] == phase]
        if len(hold) < 120 or any(t["refining"] or t["upload_bytes"] for t in hold[-60:]):
            sys.exit(f"{path} {phase} never settled")
        low = min(t["drawn"] for t in hold)
        print(f"{path} {phase} minimum {low} patches, final error {hold[-1]['drawn_error_pixels']:.2f} px")
        if low < min_patches or hold[-1]["drawn_error_pixels"] > max_error:
            sys.exit(f"{path} summit detail regression")
    # 40 fps is a promise about every frame a user sees, not the median: one frame over 25 ms
    # after startup is a visible hitch. Startup is reported apart until it has its own budget.
    late = [r for r in rows if r["phase"] != "startup"]
    start = [r for r in rows if r["phase"] == "startup"]
    over = [r["frame"] for r in late if max(r["cpu_ms"]["total"], r["gpu_ms"]) > 25.0]
    worst = max(max(r["cpu_ms"]["total"], r["gpu_ms"]) for r in late)
    print(f"{path} after startup: {len(late)} frames, worst {worst:.2f} ms, {len(over)} over 25 ms; "
          f"startup: {len(start)} frames, worst {max(max(r['cpu_ms']['total'], r['gpu_ms']) for r in start):.2f} ms")
    if over:
        print(f"{path} frames over 25 ms after startup: {over[:10]}")
        slow_runs.append(path)
if slow_runs:
    open(sys.argv[1].rsplit("/", 1)[0] + "/gate-slow.txt", "w").write("\n".join(slow_runs) + "\n")
d = json.load(open(sys.argv[1]))
cpu = d["timing"]["cpu"]["total_ms"]
gpu = (d["timing"].get("gpu") or {}).get("total_ms")
run = (d.get("terrain") or {}).get("run") or {}
quiet = run.get("quiet_frame_allocations")
print(f"CPU ms: p50 {cpu['p50_ms']:.2f}  p99 {cpu['p99_ms']:.2f}  worst {cpu['worst_ms']:.2f}  (includes streaming frames)")
if gpu:
    print(f"GPU ms: p50 {gpu['p50_ms']:.2f}  p99 {gpu['p99_ms']:.2f}  worst {gpu['worst_ms']:.2f}  (includes streaming frames)")
if quiet:
    print(f"heap allocations per quiet frame: median {quiet['median']} over {quiet['frames']} frames")
if not gpu:
    sys.exit("no GPU timing in the capture report")
if slow_runs:
    sys.exit("frame budget exceeded")
PY
    then
        # The normal runs keep the shipped frame pacing, so they carry no per-pass times or shadow
        # counters. Run each slow capture again with both diagnostics (the same deterministic replay;
        # the diagnostic frame times are inflated by one submission per pass and read the GPU back
        # every frame, so only the passes that grew and the counters mean anything) and say which
        # passes grew in the frames that were slow, and what the shadow and terrain counters were.
        if [ -s "$out/gate-slow.txt" ]; then
            step "frame budget failed: diagnosing the slow runs (--frame-passes --vsm-stats)"
            while read -r slow; do
                name=$(basename "$slow" .capture.json)
                case "$name" in
                    pressure-12) extra="--mesh-mib 12"; scene=summit-panorama ;;
                    pressure-6) extra="--mesh-mib 6"; scene=summit-panorama ;;
                    holdout) extra=""; scene=summit-holdout ;;
                    *) extra=""; scene=summit-panorama ;;
                esac
                # shellcheck disable=SC2086
                target/release/explorer --terrain "$terrain" --terrain-view "apps/explorer/scenes/$scene.json" \
                    --width 1920 --height 1080 --terrain-replay $extra --frame-passes --vsm-stats \
                    --shot "$out/$name-diagnosed.png" > "$out/$name-diagnosed.log" 2>&1 || true
                python3 - "$slow" "$out/$name-diagnosed.capture.json" <<'PY' || true
import json, statistics, sys
orig = json.load(open(sys.argv[1]))["timing"]["evidence"]["frames"]
try:
    diag = json.load(open(sys.argv[2]))["timing"]["evidence"]["frames"]
except Exception as e:
    print(f"{sys.argv[1]}: the diagnostic rerun wrote no capture ({e}); see its .log"); sys.exit(0)
slow = [r["frame"] for r in orig if r["phase"] != "startup" and max(r["cpu_ms"]["total"], r["gpu_ms"]) > 25.0]
by_id = {r["frame"]: r for r in diag}
# Typical cost of each pass in each phase of the rerun, from its frames that are not in the slow list.
typical = {}
for r in diag:
    if r["frame"] in slow:
        continue
    for name, ms in r.get("passes", []):
        typical.setdefault((r["phase"], name), []).append(ms)
typical = {k: statistics.median(v) for k, v in typical.items()}
print(f"{sys.argv[1]}: {len(slow)} slow frames; rerun rows carry passes and shadow counters")
for f in slow[:8]:
    o, d = next(r for r in orig if r["frame"] == f), by_id.get(f)
    t = o["terrain"]
    print(f"  frame {f} [{o['phase']}] cpu {o['cpu_ms']['total']:.1f} ms gpu {o['gpu_ms']:.1f} ms; terrain drawn {t['drawn']} refining {t['refining']} "
          f"reads {t['reads']} upload {t['upload_bytes']} B staged {t['staged_meshes']} mesh evictions {t['mesh_evictions']} pending pages {t['pending_pages']}")
    if not d:
        print("    no matching frame in the rerun"); continue
    v = d.get("vsm")
    if v:
        print(f"    shadows (rerun): requested {v['requested']} needed {v['needed']} drawn {v['drawn']} pending {v['pending']} overflow {v['overflow']} "
              f"resident {v['resident']} free {v['free']} bias {v['level_bias']:.2f} resets {v['resets']}")
    grown = sorted(((ms - typical.get((d["phase"], n), ms), n, ms) for n, ms in d.get("passes", [])), reverse=True)[:4]
    print("    passes that grew (rerun, over this phase's typical): " + ", ".join(f"{n} +{g:.2f} ms ({ms:.2f})" for g, n, ms in grown))
# The rerun's own worst frames, in case this run's hitches fell elsewhere.
worst = sorted((r for r in diag if r["phase"] != "startup"), key=lambda r: -r["cpu_ms"]["total"])[:3]
for r in worst:
    v = r.get("vsm") or {}
    print(f"  rerun worst: frame {r['frame']} [{r['phase']}] cpu {r['cpu_ms']['total']:.1f} ms, shadows drawn {v.get('drawn')} pending {v.get('pending')} needed {v.get('needed')}")
PY
            done < "$out/gate-slow.txt"
        fi
        exit 1
    fi
    echo
    echo "check passed; captures and their .capture.json files are in $out"
else
    echo
    echo "check passed, but the terrain capture was SKIPPED: $terrain is not cooked."
    echo "See crates/terrain/README.md (Regional elevation) to cook it."
fi
