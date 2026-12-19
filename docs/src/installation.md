# Installation
To install MadNLP, run
```julia
pkg> add MadNLP
```

By default, MadNLP uses the sparse linear solver MUMPS.
The other linear solvers are package extensions: they are available as soon as the
package they wrap is loaded alongside MadNLP.

## GPU support
On NVIDIA GPUs, install CuMadNLP:
```julia
pkg> add CuMadNLP
```
On AMD GPUs, install RocMadNLP. It uses SparseDirectSolver.jl as its default linear solver,
and needs Julia 1.13:
```julia
pkg> add RocMadNLP
```
On Intel GPUs, install OneMadNLP, which also needs Julia 1.13:
```julia
pkg> add OneMadNLP
```
Intel Arc GPUs have no `Float64`, so models on them must use `Float32`.

On Apple GPUs, install MtlMadNLP, which also needs Julia 1.13:
```julia
pkg> add MtlMadNLP
```
Metal has no `Float64`, so models must use `Float32`. Sparse models use SparseDirectSolver.jl, and dense
models factorize on the host. See [Running MadNLP on Apple silicon](@ref).

All of them load MadNLPCore and set the default options for models whose data live on the GPU.
They do not load MadNLP, so they bring no CPU linear solver: load MadNLP as well to solve
a model on the CPU or to use `MadNLP.Optimizer` with JuMP.

## HSL linear solvers
Obtain a license and download [HSL_jll.jl](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL).
Install the package into your current environment using:
```julia
import Pkg
Pkg.develop(path = "/full/path/to/HSL_jll.jl")
```

If the user has already compiled the HSL solver library, one can
simply override the path to the artifact by editing `~/.julia/artifacts/Overrides.toml`
```
# replace HSL_jll artifact /usr/local/lib/libhsl.so
ecece3e2c69a413a0e935cf52e03a3ad5492e137 = "/usr/local"
```

Once HSL_jll has been installed on your machine, `Ma27Solver`, `Ma57Solver`, `Ma77Solver`,
`Ma86Solver` and `Ma97Solver` are available in MadNLP, which loads HSL.jl.

## Pardiso linear solvers
The Pardiso solvers use [Pardiso.jl](https://github.com/JuliaSparse/Pardiso.jl):
```julia
pkg> add Pardiso
julia> using MadNLP, Pardiso
```
`PardisoMKLSolver` uses the Pardiso solver of Intel MKL.
`PanuaPardisoSolver` uses [Panua Pardiso](https://panua.ch/), which needs a license;
see the documentation of Pardiso.jl for its installation.

## Krylov iterative refinement
MadNLP and the GPU packages load [Krylov.jl](https://github.com/JuliaSmoothOptimizers/Krylov.jl),
so the option `iterator = KrylovIterator` is always available. It refines the solution of the
KKT system with GMRES preconditioned by the factorized KKT system, and is the default under
`ShiftedPreset`.
