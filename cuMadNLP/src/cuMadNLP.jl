"""
    cuMadNLP

Entry point of MadNLP on NVIDIA GPUs. Loads MadNLPCore with the GPU KKT systems of
MadCore's GPU extensions and the cuSOLVER and cuDSS linear solvers. Models on `CuVector` are
solved by default with the augmented KKT system and cuDSS, after Ruiz scaling and a dual
shift of the factorized matrix, with GMRES refinement, the quality-function barrier rule and
slack reset: the default preset, [`ShiftedPreset`](@ref).
"""
module cuMadNLP

import MadCore, MadNLPCore
import CUDACore, CUDSS, cuBLAS, cuSOLVER, cuSPARSE
using CUDACore: CuVector, CUDABackend
import PrecompileTools
import Krylov   # GMRES refinement (KrylovIterator) of the default options

using MadNLPCore
for name in names(MadNLPCore)
    name === :MadNLPCore && continue
    @eval export $name
end
using MadCore: LapackCUDASolver, CUDSSSolver
export LapackCUDASolver, CUDSSSolver, CUDABackend

# Solve small problems on the GPU during precompilation, so the solver's GPU code is cached
# in this package image (needs a functional GPU at precompile time).
PrecompileTools.@compile_workload begin
    CUDACore.functional() &&
        MadNLPCore._precompile_gpu(CuVector, Float64, "cuMadNLP"; linear_solvers = (LapackCUDASolver,))
end

end # module
