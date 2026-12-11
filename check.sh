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

step "capture: material fixtures"
cargo run -q --release -p explorer --bin explorer -- \
    --shot "$out/material-sandbox.png" --width 1920 --height 1080

terrain=target/regional-elevation/rosengarten-terrain
view=apps/explorer/scenes/summit-panorama.json
if [ -d "$terrain" ]; then
    step "capture: snow panorama, summit view"
    cargo run -q --release -p explorer --bin explorer -- \
        --terrain "$terrain" --terrain-view "$view" \
        --width 1920 --height 1080 --shot "$out/snow-panorama.png"
    step "frame budget (25 ms on the GPU)"
    python3 - "$out/snow-panorama.capture.json" <<'PY'
import json, sys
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
if gpu["p50_ms"] > 25.0:
    sys.exit(f"GPU p50 {gpu['p50_ms']:.2f} ms is over the 25 ms frame budget")
PY
    echo
    echo "check passed; captures and their .capture.json files are in $out"
else
    echo
    echo "check passed, but the terrain capture was SKIPPED: $terrain is not cooked."
    echo "See crates/terrain/README.md (Regional elevation) to cook it."
fi
