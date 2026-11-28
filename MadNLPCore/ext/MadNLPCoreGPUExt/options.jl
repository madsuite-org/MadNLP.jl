# Option presets for models whose data live on a GPU. The GPU entry points choose the linear
# solvers through `default_sparse_solver` and `default_dense_solver`, and the options of a sparse
# solver through `default_options(nlp, preset, kkt_system, linear_solver)`.
# The preset sets the rest; on a GPU it is `ShiftedPreset` by default.

MadNLPCore.default_preset(::MadNLPCore.AbstractNLPModel{T, <:AbstractGPUVector{T}}) where {T} = MadNLPCore.ShiftedPreset

function MadNLPCore.MadNLPOptions{T}(
        nlp::MadNLPCore.AbstractNLPModel{T, VT};
        preset::Type{<:MadNLPCore.AbstractPreset} = MadNLPCore.default_preset(nlp),
        dense_callback = MadNLPCore.is_dense_callback(nlp),
        callback = dense_callback ? MadNLPCore.DenseCallback : MadNLPCore.SparseCallback,
        kkt_system = dense_callback ? MadNLPCore.DenseCondensedKKTSystem : MadNLPCore.preset_kkt_system(preset),
        linear_solver = dense_callback ? MadNLPCore.default_dense_solver(nlp) : MadNLPCore.default_sparse_solver(nlp),
        tol = MadNLPCore.get_tolerance(T, kkt_system),
    ) where {T, VT <: AbstractGPUVector{T}}
    return MadNLPCore.options_with_preset(T, preset, tol, callback, kkt_system, linear_solver)
end

# SparseDirectSolver.jl (AMD, Intel and Apple GPUs) under ShiftedPreset: LDLᵀ without pivoting, on the fused pipeline where
# SparseDirectSolver has it, after matching with scaling, with pivots below the bound perturbed to it: a nonzero pivot
# keeps its own sign (CHOLMOD's dbound), so that the inertia still shows a pivot of the wrong sign, and a zero pivot takes
# the sign of its block (positive for the primal rows, negative for the dual rows); no iterative refinement in the
# solver. The matching depends on the values, so the analysis waits for the first matrix; later factorizations keep it.
# Without matching, nested dissection bounds many more pivots and the solves lose accuracy (benchmark job 344: 1455 of
# 1582 solved, against 1448 for CHOLMOD under the same preset).
function MadNLPCore.default_options(
        ::MadNLPCore.AbstractNLPModel{T, <:AbstractGPUVector{T}}, ::Type{MadNLPCore.ShiftedPreset},
        ::Type{MadNLPCore.SparseKKTSystem}, ::Type{SDSSolver},
    ) where {T}
    opt = MadNLPCore.default_options(SDSSolver)
    opt.sds_factorization = :ldl
    opt.sds_pivoting = :none
    opt.sds_matching = "algo6"
    opt.sds_deferred_analysis = true
    opt.sds_pivot_epsilon = Float64(MadNLPCore.preset_perturbation(T))
    opt.sds_pivot_sign = :zero_block
    opt.sds_ir = 0
    return opt
end

# SparseDirectSolver.jl on the condensed system, under any preset: Cholesky of the positive definite
# matrix, without pivoting, matching or pivot epsilon, on the pipeline SparseDirectSolver chooses (the fused one on
# CUDA, AMDGPU and oneAPI), as cuDSS. A failed factorization reports a wrong inertia, on which the
# solver retries with a larger equality shift.
function MadNLPCore.default_options(
        ::MadNLPCore.AbstractNLPModel{T, <:AbstractGPUVector{T}}, ::Type{MadNLPCore.SparseCondensedKKTSystem}, ::Type{SDSSolver},
    ) where {T}
    opt = MadNLPCore.default_options(SDSSolver)
    opt.sds_factorization = :cholesky
    opt.sds_deferred_analysis = true
    # no pivot raised to an epsilon: a pivot that is not positive fails the factorization, as cuDSS's
    # (`cudss_pivot_epsilon = 0`), so that the solver retries with a larger shift
    opt.sds_pivot_epsilon = 0.0
    return opt
end

# SparseDirectSolver.jl on the augmented system under AugmentedPreset: LDLᵀ with Bunch-Kaufman pivoting
# and matching, as cuDSS under the same preset, with the analysis redone when MadNLP's refinement
# rejects a solve (as `cudss_reanalyze_on_improve`).
function MadNLPCore.default_options(
        ::MadNLPCore.AbstractNLPModel{T, <:AbstractGPUVector{T}}, ::Type{MadNLPCore.AugmentedPreset},
        ::Type{MadNLPCore.SparseKKTSystem}, ::Type{SDSSolver},
    ) where {T}
    opt = MadNLPCore.default_options(SDSSolver)
    opt.sds_factorization = :ldl
    opt.sds_pivoting = :bk
    opt.sds_matching = "algo6"
    opt.sds_deferred_analysis = true
    opt.sds_reanalyze_on_improve = true
    return opt
end
