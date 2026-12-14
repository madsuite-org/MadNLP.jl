"""
    CuMadNLP

Entry point of MadNLP on NVIDIA GPUs. Loads MadNLPCore with the GPU KKT systems of
MadCore's GPU extensions and the cuSOLVER and cuDSS linear solvers. Models on `CuVector` are
solved by default with the augmented KKT system and cuDSS, after Ruiz scaling and a dual
shift of the factorized matrix, with GMRES refinement, the quality-function barrier rule and
slack reset: the default preset, [`ShiftedPreset`](@ref).
"""
module CuMadNLP

import MadCore, MadNLPCore
import CUDACore, CUDSS, cuBLAS, cuSOLVER, cuSPARSE
using CUDACore: CuVector, CUDABackend
import PrecompileTools
import Krylov   # GMRES refinement (KrylovIterator) of the default options
import KrylovPreconditioners   # sparse products with kept cuSPARSE plans (MadCoreGPU extension)
# KrylovPreconditioners' CUDA methods load with the CUDA package itself, not with CUDACore: loading it here
# gives the KKT systems the same operators in the precompile workload and in a user's session
import CUDA

using MadNLPCore
for name in MadNLPCore.reexported_names()
    @eval import MadNLPCore: $name
    @eval export $name
end
using MadCore: LapackCUDASolver, CUDSSSolver
export LapackCUDASolver, CUDSSSolver, CUDABackend

include("precompile.jl")

end # module
