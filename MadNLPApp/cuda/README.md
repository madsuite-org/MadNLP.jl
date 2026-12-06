# CuMadNLPApp: libcumadnlp

MadNLP on a CUDA GPU (cuMadNLP, cuDSS) as a cnlp solver library, built separately from the
CPU library (`MadNLPApp/trim`, libmadnlp). The entry point is `cnlp_solve_device`;
`cnlp_solve` (a host problem) is refused with a message pointing to libmadnlp. The device
path is MadNLPApp's own (`src/solver.jl` and `src/device.jl` are included), without the CPU
solvers (MUMPS, HSL, Krylov), the AMPL interface and the dense GPU solver.

## Building

Needs Julia 1.14 and a CUDA GPU (the precompile workload solves on it):

```sh
julia +1.14 --project=MadNLPApp/cuda/build -e 'using Pkg; Pkg.instantiate()'
julia +1.14 --project=MadNLPApp/cuda/build MadNLPApp/cuda/build/build.jl OUT
```

`OUT/cumadnlp` is the bundle (`lib/libcumadnlp.so`, a private Julia runtime) and
`OUT/artifacts/cuda-HASH` the CUDA libraries it needs, a separate download listed in the
bundle's `ARTIFACTS` file, as for MadNLPApp.

## What the build leaves out

The JLLs of `build/deps` load a library only when its file is in the bundle
(`MadNLPApp: a library left out`), so the build removes what a GPU solve does not use:
cuFFT, cuRAND, cuSOLVER and cuSOLVERMg, CUPTI and nvperf from the CUDA libraries;
CUDA_Driver_jll's forward-compatible driver (the system driver is used); pocl; CUDA_Compiler_jll
except `ptxas`; the image's debug information and static symbol table. Julia's code generator
stays, so that a GPU or an option the image was not compiled for still works (compiled on
first use).

## Nothing compiled at run time

- The precompile workload solves on the GPU and compiles the kernels for compute
  capabilities 7.0 to 9.0 (`MADNLPAPP_CUDA_CAPS`); `build/precompile_statements.jl` holds the
  method instances that traced runs still compiled.
- From Julia 1.14, writing an image with native code leaves GPUCompiler's cached kernels out of
  their MethodInstances' caches (`jl_rewrite_mi_caches`). The build records them
  (`keep_kernels!`) and `__init__` inserts them again (`relink_kernels!`); without this every
  kernel is compiled when the library loads.
- When the library loads it brings up the GPU and solves a tiny problem (`MADNLPAPP_WARMUP=0`
  skips it), so a caller's first solve does not pay for the CUDA context, the library handles
  and loading the kernels.

`MADNLPAPP_TRACE=1` reports the warm-up's time and, after each solve, the Julia methods and GPU
kernels compiled at run time (0 for the cases above). `cumadnlp_debug()` reports the kernels
the image carries and how many were reinserted.
