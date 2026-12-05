#!/usr/bin/env bash
# Compile the driver with `juliac --trim=safe` and run it: the build fails if any call reachable
# from its `main` would be dispatched at run time. Needs Julia 1.14 and JuliaC
# (`julia -e 'using Pkg; Pkg.Apps.add("JuliaC")'`, which installs `juliac` in ~/.julia/bin).
set -euo pipefail
cd "$(dirname "$0")"
julia --project=. -e 'using Pkg; Pkg.instantiate()'
juliac --output-exe madnlp_trim --bundle build --trim=safe --experimental .
build/bin/madnlp_trim 1000
