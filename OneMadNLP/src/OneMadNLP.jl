"""
    OneMadNLP

Entry point of MadNLP on Intel GPUs. Loads MadNLPCore with the GPU KKT systems of
MadCore's GPU extensions, the oneMKL solvers and SparseDirectSolver.jl. Models on `oneVector` are solved
with [`ShiftedPreset`](@ref MadNLPCore.ShiftedPreset) by default: the augmented KKT system
with the LDLᵀ factorization of [`SDSSolver`](@ref) with diagonal pivoting.
"""
module OneMadNLP

import MadCore, MadNLPCore
import oneAPI
using oneAPI: oneVector, oneAPIBackend
import PrecompileTools
# SparseDirectSolver loads MadCoreSDSExt, which implements SDSSolver.
import SparseDirectSolver
import Krylov   # GMRES refinement (KrylovIterator) of ShiftedPreset

using MadNLPCore
for name in MadNLPCore.reexported_names()
    @eval import MadNLPCore: $name
    @eval export $name
end
using MadCore: LapackOneMKLSolver, SDSSolver
export LapackOneMKLSolver, SDSSolver, oneAPIBackend

_has_fp64() = oneAPI.oneL0.module_properties(oneAPI.device()).fp64flags != 0

# Solve small problems on the GPU during precompilation, so the solver's GPU code is cached
# in this package image (needs a functional GPU at precompile time). Arc GPUs have no native Float64.
# `oneAPI.functional()` is false while precompiling; `can_precompile` initializes the driver
# for precompile workloads and checks the GPU is usable.
PrecompileTools.@compile_workload begin
    oneAPI.can_precompile() && MadNLPCore._precompile_gpu(
        oneVector, _has_fp64() ? Float64 : Float32, "OneMadNLP"; sizes = (100, 4096),
    )
end

end # module
