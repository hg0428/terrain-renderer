#!/bin/sh
# Reproduce the paired 09 bank experiments from the renderer root.
set -eu
sun=76
count=18
phase=0
mound=0
view=70
shape=cluster
case "$1" in
    coarse) cell=10 radius=.18 cells=6 across=3 height=13 bend=.14 ripple=0 pitch=.22 ;;
    fine) cell=5 radius=.09 cells=12 across=6 height=13 bend=.14 ripple=0 pitch=.22 ;;
    wave) cell=5 radius=.09 cells=12 across=10 height=5.5 bend=.10 ripple=.155 pitch=.30 ;;
    drift) cell=5 radius=.09 cells=18 across=14 height=10.5 bend=.10 ripple=.24 pitch=.42 sun=80 count=22 ;;
    mound|deposited|grazing|facets)
        cell=5 radius=.09 cells=22 across=21 height=7 bend=0 ripple=0 pitch=.18 sun=78 mound=50 count=20
        if [ "$1" = facets ]; then shape=prism; fi
        if [ "$1" = grazing ]; then view=76; fi ;;
    plain)
        cell=5 radius=.09 cells=22 across=17 height=8 bend=.14 ripple=0 pitch=.48 sun=78 count=20 ;;
    shoulder|variable|soft)
        cell=5 radius=.09 cells=22 across=17 height=8 bend=.14 ripple=.52 pitch=.48 sun=78 count=20
        if [ "$1" != shoulder ]; then phase=2.2; fi
        if [ "$1" = soft ]; then ripple=.30; fi ;;
    *) echo 'unknown bank' >&2; exit 2 ;;
esac
case "${2:-all}" in
    disc|broad|eye|native|repeat|short|forward|reciprocal|middle|prefix|all) ;;
    *) echo 'unknown capture type' >&2; exit 2 ;;
esac
case "$1/${2:-all}" in
    facets/disc|facets/all) echo 'disc integration requires spherical components' >&2; exit 2 ;;
esac
bank="$1"
out="${OUT:-lab/out/powder-pairs}/$bank"
mkdir -p "$out"
trace_film() {
    name="$1"
    shift
    if [ "$bank" = deposited ] || [ "$bank" = grazing ] || [ "$bank" = facets ]; then
        set -- --layer-mm .18 --packet-radius-mm .72 --packet-peak-mm .13 --layer-seed 4709 "$@"
    fi
    if [ "$mound" != 0 ]; then
        set -- --mound-radius-mm "$mound" --centre-x-mm -18 --centre-y-mm 12 "$@"
    fi
    target/release/snow-grains photon-film --shape "$shape" --phi .1636 --cell-mm "$cell" \
        --r-mm "$radius" --depth-mm 4 --grain-rays 48 --crest-mm "$height" \
        --crest-cells "$cells" --across-cells "$across" --bend "$bend" \
        --ripple-mm "$ripple" --ripple-count "$count" --view-zen "$view" --view-az 170 \
        --phase-rms "$phase" --sun-zen "$sun" --sun-az 10 --out "$out/$name" "$@"
}
native_film() {
    film_name="$1"
    shift
    trace_film "$film_name" --width 504 --height 336 --pixel-mm "$(awk -v p="$pitch" 'BEGIN {printf "%.17g", p/3}')" \
        --sky-photons 0 "$@"
}
case "${2:-all}" in
    disc|all)
        native_film disc --disc-samples 8 --photons 0 --nx 4 ;;
    reciprocal)
        for seed in 8571 9163; do
            native_film "camera-$seed" --film-seed "$seed" --photons 0 --nx 9 \
                --camera-sky-spp 384 --camera-sun-deg 3,7,9
        done ;;
    middle)
        for seed in 5717 3061; do
            native_film "middle-$seed" --film-seed "$seed" --photons 0 --nx 33 \
                --camera-sky-spp 160 --camera-sun-deg 3,7,9 --camera-sun-first 9
        done ;;
    native|forward|short|prefix)
        # Replay each launch up to the camera guide's stopping event. No
        # roulette occurs in this prefix, so subtraction isolates later exits.
        prefix=''
        limit=1024
        if [ "$2" = short ]; then
            prefix='short-'
            limit=9
        elif [ "$2" = prefix ]; then
            prefix='prefix-'
            limit=33
        elif [ "$2" = native ]; then
            native_film guide --film-seed 339 --photons 0 --nx 4 --guide-spp 32
        fi
        for seed in 1223 9887 29105; do
            n=3200000
            if [ "$seed" = 29105 ]; then n=2400000; fi
            native_film "$prefix$seed" --film-seed "$seed" --photons "$n" --nx "$limit" \
                --roulette-after 256 --roulette-survival .92
        done ;;
esac
case "${2:-all}" in
    native|repeat)
        seed=6412
        if [ "$2" = repeat ]; then seed=7329; fi
        native_film "escape-$seed" --film-seed "$seed" --photons 0 --nx 9 \
            --camera-sky-spp 384 --escape-guide-deg 9 ;;
esac
case "${2:-all}" in
    broad|all)
        for seed in 451 672; do
            trace_film "$seed" --width 168 --height 112 --pixel-mm "$pitch" --film-seed "$seed" \
                --photons 1100000 --sky-photons 450000 --nx 1024 --roulette-after 256 --roulette-survival .92
        done ;;
esac
case "${2:-all}" in
    eye|all)
        for seed in 207 819; do
            trace_film "$seed" --width 168 --height 112 --pixel-mm "$pitch" --film-seed "$seed" \
                --photons 0 --sky-photons 0 --camera-sky-spp 8 --nx 1024
        done ;;
esac
