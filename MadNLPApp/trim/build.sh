#!/usr/bin/env bash
# Compile MadNLPAppTrim with `juliac --trim=safe` into OUT/madnlp (lib/libmadnlp.so, a cnlp
# solver library). Needs Julia 1.14 (`julia +beta`) and JuliaC in the environment JULIAC_ENV.
#   build.sh OUT
set -euo pipefail
cd "$(dirname "$0")"
OUT=$(realpath -m "$1")
JULIA=${JULIA:-julia +beta}
$JULIA --project=. -e 'using Pkg; Pkg.instantiate()'
mkdir -p "$OUT/madnlp/lib"
$JULIA --project="$JULIAC_ENV" -m JuliaC --output-lib "$OUT/madnlp/lib/libmadnlp" --project=. \
    --compile-ccallable --trim=safe --experimental --bundle "$OUT/madnlp" --privatize libentry.jl
