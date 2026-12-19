#!/usr/bin/env bash
# Fetches the CC0 environment maps the photoreal benchmarks light with (Poly Haven, via the
# three.js examples) into bench/photoreal/hdr/, which git ignores.
set -eu
cd "$(dirname "$0")"
mkdir -p hdr
for f in san_giuseppe_bridge_2k venice_sunset_1k quarry_01_1k pedestrian_overpass_1k blouberg_sunrise_2_1k spruit_sunrise_1k moonless_golf_1k; do
    [ -s hdr/$f.hdr ] || curl -sfL -o hdr/$f.hdr "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/textures/equirectangular/$f.hdr"
done
ls -l hdr
