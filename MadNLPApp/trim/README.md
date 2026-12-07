# MadNLPAppTrim: libmadnlp, trimmed

MadNLP on the CPU as a cnlp solver library (`cnlp_solve`, `madnlp_solve`), compiled with
`juliac --trim=safe`: the image holds only the code reachable from the entry points, so the
bundle is small and loads in milliseconds. The GPU library is built separately
(`MadNLPApp/cuda`, libcumadnlp).

The solver is built with its component types fixed, as in `MadNLPCore/test/trim` (sparse
augmented KKT system, LDLFactorizations, Richardson refinement), and the options a caller can
set are `tol`, `acceptable_tol`, `max_iter`, `max_wall_time` and `print_level`; any other option
is refused with a message. The cnlp result is written with an `NTuple{128, UInt8}` status text
(CNLPLib's `ntuple(f, 128)` is not inferred to a fixed length, which `--trim=safe` rejects).

## Building

Needs Julia 1.14 (`--trim=safe` fails on 1.12 in Base) and JuliaC in the environment `JULIAC_ENV`:

```sh
JULIAC_ENV=path/to/env/with/JuliaC MadNLPApp/trim/build.sh OUT
```

`OUT/madnlp/lib/libmadnlp.so` is the library, with a private Julia runtime.
