#!/usr/bin/env bash
# Build rmsis's separate C ABI adapter and unmodified original NRL MSIS 2.1.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-"$ROOT/target/msis21"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ ! -d "$OUT/rmsis/.git" ]; then
  git clone https://github.com/jvierine/rmsis "$OUT/rmsis"
fi
git -C "$OUT/rmsis" checkout fc707387617885de749dcc516c306a74227cf1b5
ARCHIVE=${NRLMSIS_ARCHIVE:-"$OUT/nrlmsis2.1.tar.gz"}
if [ ! -f "$ARCHIVE" ]; then
  curl -fL --connect-timeout 20 --max-time 180 \
    https://map.nrl.navy.mil/map/pub/nrl/NRLMSIS/NRLMSIS2.1/nrlmsis2.1.tar.gz -o "$ARCHIVE"
fi
mkdir -p "$OUT/source" "$OUT/build"
tar xzf "$ARCHIVE" -C "$OUT/source"
cd "$OUT/build"
SUFFIX=so
if [ "$(uname -s)" = Darwin ]; then SUFFIX=dylib; fi
gfortran -cpp -DDBLE -O2 -fPIC -shared -ffree-line-length-none \
  "$OUT/source/msis_constants.F90" "$OUT/source/msis_utils.F90" \
  "$OUT/source/msis_init.F90" "$OUT/source/msis_gfn.F90" \
  "$OUT/source/msis_tfn.F90" "$OUT/source/msis_dfn.F90" \
  "$OUT/source/msis_calc.F90" "$OUT/rmsis/ffi/msis21_bridge.f90" \
  -o "$OUT/librmsis21.$SUFFIX"
printf 'NRLMSIS 2.1 backend: %s\nParameters: %s\n' "$OUT/librmsis21.$SUFFIX" "$OUT/source/msis21.parm"
