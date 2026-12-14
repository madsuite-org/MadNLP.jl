"""
    RocMadNLP

Entry point of MadNLP on AMD GPUs. Loads MadNLPCore with the GPU KKT systems of
MadCore's GPU extensions, the rocSOLVER solvers and SparseDirectSolver.jl. Models on `ROCVector` are
solved with [`ShiftedPreset`](@ref MadNLPCore.ShiftedPreset) by default: the augmented KKT
system with the LDLᵀ factorization of [`SDSSolver`](@ref) with diagonal pivoting.
"""
module RocMadNLP

import MadCore, MadNLPCore
import AMDGPU
using AMDGPU: ROCVector, ROCBackend
import PrecompileTools
# SparseDirectSolver loads MadCoreSDSExt, which implements SDSSolver.
import SparseDirectSolver
import Krylov   # GMRES refinement (KrylovIterator) of ShiftedPreset
import KrylovPreconditioners   # sparse products with kept rocSPARSE plans (MadCoreGPU extension)

using MadNLPCore
for name in MadNLPCore.reexported_names()
    @eval import MadNLPCore: $name
    @eval export $name
end
using MadCore: LapackROCmSolver, SDSSolver
export LapackROCmSolver, SDSSolver, ROCBackend

# Solve small problems on the GPU during precompilation, so the solver's GPU code is cached
# in this package image (needs a functional GPU at precompile time).
PrecompileTools.@compile_workload begin
    AMDGPU.functional() && MadNLPCore._precompile_gpu(ROCVector, Float64, "RocMadNLP"; sizes = (100, 4096))
end

end # module
