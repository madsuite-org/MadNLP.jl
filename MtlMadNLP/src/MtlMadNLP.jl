"""
    MtlMadNLP

Entry point of MadNLP on Apple GPUs. Loads MadNLPCore with the GPU KKT systems of MadCore
and SparseDirectSolver.jl. Models on `MtlVector` are solved with
[`ShiftedPreset`](@ref MadNLPCore.ShiftedPreset) by default: the augmented KKT system with the
LDLᵀ factorization of [`SDSSolver`](@ref) with diagonal pivoting. Metal has no `Float64`, so models use
`Float32`, with the shift and the pivot bound of
[`preset_perturbation`](@ref MadNLPCore.preset_perturbation)`(Float32)`.
Dense models are solved with `LapackCPUSolver`, which factorizes on the host. Load
AppleAccelerate to run it on Accelerate, and build dense models in `Metal.SharedStorage` to
avoid copies to the host (see the Apple silicon tutorial).
"""
module MtlMadNLP

import MadCore, MadNLPCore
# GPUArrays is a trigger of MadCoreMetalExt, which defines the sparse matrix type.
import GPUArrays, Metal
using Metal: MtlVector, MetalBackend
import PrecompileTools
# SparseDirectSolver loads MadCoreSDSExt, which implements SDSSolver.
import SparseDirectSolver
import Krylov   # GMRES refinement (KrylovIterator) of ShiftedPreset

using MadNLPCore
for name in MadNLPCore.reexported_names()
    @eval import MadNLPCore: $name
    @eval export $name
end
using MadCore: SDSSolver
export SDSSolver, MetalBackend

# Solve small problems on the GPU during precompilation, so the solver's GPU code is cached
# in this package image (needs a functional GPU at precompile time). Metal has no Float64.
# `Metal.functional()` is false while precompiling (Metal skips its initialization then),
# so check for Apple silicon instead; `_precompile_gpu` reports a failure as a warning.
PrecompileTools.@compile_workload begin
    if Sys.isapple() && Sys.ARCH === :aarch64
        # Metal does not load MPSGraph while precompiling either, and the solver's sorts use
        # it; Metal's own workload loads it the same way.
        Metal.load_framework("MetalPerformanceShadersGraph")
        MadNLPCore._precompile_gpu(MtlVector, Float32, "MtlMadNLP"; sizes = (100, 4096))
    end
end

end # module
