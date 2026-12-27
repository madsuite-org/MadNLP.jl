module MadCoreGPUExt

import LinearAlgebra
import SparseArrays: SparseMatrixCSC, nonzeros, nnz, getcolptr, rowvals
import LinearAlgebra: Symmetric, mul!, norm, dot

# GPU abstractions
import Adapt: adapt
import GPUArraysCore: AbstractGPUVector, AbstractGPUMatrix, AbstractGPUArray, @allowscalar
import GPUArrays: AbstractGPUSparseMatrixCSC
# Kernels
import AcceleratedKernels   # the merged reductions of IPM/kernels.jl
import KernelAbstractions: @kernel, @index, synchronize, @Const, get_backend, @localmem, @synchronize

import MadCore: NLPModels
import MadCore
import MadCore:
    @kwdef, MadNLPLogger, @debug, @warn, @error,
    AbstractOptions, AbstractLinearSolver, AbstractNLPModel, set_options!,
    SymbolicException, FactorizationException, SolveException, InertiaException,
    introduce, factorize!, solve!, improve!, is_inertia, inertia, tril_to_full!,
    LapackOptions, input_type, is_supported, default_options,
    setup_cholesky!, setup_lu!, setup_qr!, setup_evd!, setup_bunchkaufman!,
    factorize_cholesky!, factorize_lu!, factorize_qr!, factorize_evd!, factorize_bunchkaufman!,
    solve_cholesky!, solve_lu!, solve_qr!, solve_evd!, solve_bunchkaufman!
import MadCore:
    get_barrier_term, get_varphi, get_inf_du, get_inf_compl, get_min_complementarity, get_average_complementarity,
    get_varphi_d, get_alpha_max, get_alpha_z, get_rel_search_norm, SubVector, count_lu_bounds

# A GPU vector, a view of one through an index vector, or an active view of the bounds: each more
# specific than the CPU methods' `SubVector`, which would otherwise index element by element
const AbstractGPUVectorOrSubVector{T, VT <: AbstractGPUVector{T}} = Union{AbstractGPUVector{T}, SubVector{T, VT}, MadCore.ActiveVector{T, VT}}

# In a kernel, the active entries of a buffer are its first `count[]`. `view` passes its indices
# through `ToGPU` to upload them, which must keep the range active.
import Adapt, GPUArrays
Adapt.adapt_structure(to, r::MadCore.ActiveOneTo) = Base.OneTo(r.count[])
Adapt.adapt_structure(::GPUArrays.ToGPU, r::MadCore.ActiveOneTo) = r
include("active.jl")

include("KKT/kernels_dense.jl")
include("KKT/kernels_sparse.jl")
include("KKT/kernels_qn.jl")
include("utils.jl")
include("KKT/gpu_dense.jl")
include("KKT/gpu_sparse.jl")
include("KKT/gpu_qn.jl")
include("IPM/utils.jl")
include("IPM/kernels.jl")
include("scaling.jl")

# Fallback that fires when a GPU array reaches sparse-matrix construction but no
# backend extension is active. The real overrides (CuSparseMatrixCSC /
# ROCSparseMatrixCSC) are strictly more specific and win once their extension
# loads; without them the call would otherwise hit the generic CPU
# `SparseMatrixCSC` constructor and fail with a cryptic MethodError.
function MadCore._get_sparse_csc(dims, colptr::AbstractGPUVector, rowval, nzval)
    error(
        "MadCore: cannot build a GPU sparse KKT system because the GPU backend " *
            "extension is not loaded. Load the GPU package (CUDA, AMDGPU, oneAPI or Metal) before " *
            "solving a model with GPU arrays.",
    )
end

end # module
