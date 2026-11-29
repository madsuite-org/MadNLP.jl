module MadCoreSDSExt

import MadCore
import SparseDirectSolver
import SparseArrays: SparseMatrixCSC

const SDS = SparseDirectSolver

"""
    SDSSolverOptions

Options of [`MadCore.SDSSolver`](@ref), passed as keywords of `madnlp`.

* `sds_factorization::Symbol = :ldl`: `:cholesky` factors the KKT matrix as symmetric
  positive definite; `:ldl` as symmetric indefinite, reporting the inertia from the signs of
  `D`. The default is `:ldl`, as `cudss_algorithm` for cuDSS.
* `sds_pivoting::Symbol = :none`: `:ldl` only. `:none` factors in the pivot order of the
  analysis, `:diagonal` uses 1×1 diagonal pivoting inside each front (`pivot_type = 'D'`, as
  cuDSS's automatic pivoting for symmetric matrices), `:bk` in-front Bunch-Kaufman pivoting.
  `:none` and `:diagonal` run on the fused pipeline where SparseDirectSolver has it (NVIDIA, AMD
  and Intel GPUs), `:bk` on the stock pipeline. On the fused pipeline `:diagonal` pivots in the
  fronts of width at most 64; wider fronts are factored without interchanges.
* `sds_matching::String = "none"`: `:ldl` only, the `matching_alg` of the analysis (`"none"`, or
  `"algo1"` to `"algo6"`; `"algo6"` is the automatic matching with scaling, as cuDSS's default).
* `sds_deferred_analysis::Bool = false`: run the analysis at the first factorization, so that a
  value-dependent analysis (matching, 2×2 pivot pairs) sees the first KKT matrix.
* `sds_pivot_threshold`: `:diagonal` and `:bk` only, the in-front acceptance threshold.
* `sds_pivot_epsilon`: `:ldl`: pivots below this magnitude are replaced by pivots of this magnitude,
  with the sign `sds_pivot_sign` gives them. `:cholesky`: pivots in `[0, ε]` are raised to ε, and `0`
  makes such a pivot fail the factorization (cuDSS's `pivot_epsilon = 0`, which the condensed systems
  rely on). `nothing`: SparseDirectSolver's default (`1e-13` in `Float64`).
* `sds_pivot_sign::Symbol = :block`: `:ldl` only, the sign of a replaced pivot. `:block`: the sign
  of its block, positive for the primal and negative for the dual rows. `:keep`: its own sign, zero
  becoming positive (CHOLMOD's `dbound`), so that the inertia still shows a pivot of the wrong sign.
  `:zero_block`: the sign of its block for a pivot that is exactly zero, its own sign otherwise.
* `sds_matching_scaling::Bool = true`: with `sds_matching`, factor the values scaled by the
  matching; `false`: the matching shapes the ordering and the 2×2 pairs only, and the values are
  factored unscaled, so that `sds_pivot_epsilon` bounds the pivots in the units of the KKT matrix.
* `sds_matching_shift::Float64 = 0.0`: with `sds_matching`, a shift of the diagonal seen by the
  matching only (`+` on the primal rows, `−` on the dual rows); it bounds the matching's scale
  factors on the structurally zero dual diagonal and never reaches the factorization.
* `sds_ir::Int = 0`: the steps of iterative refinement inside SparseDirectSolver after every
  solve (as `cudss_ir` for cuDSS).
* `sds_reordering::String = "algo4"`: the `reordering_alg` of the analysis (`"algo4"` is nested
  dissection, `"algo3"` AMD, `"default"` the cost-model choice).
* `sds_tuning`: performance settings (a `SparseDirectSolver.SDSTuning`); `nothing` selects the
  profile of the GPU architecture.
* `sds_user_perm`: a 1-based permutation that replaces the reordering: row and column `i` of
  the factorized matrix are row and column `sds_user_perm[i]`. The option `kkt_ordering` sets
  it (see [`MadCore.set_permutation!`](@ref)).
* `sds_fused`: run the fused pipeline (`true`) or the stock one (`false`); `nothing` lets
  SparseDirectSolver choose. `:bk` runs the stock pipeline; `sds_fused = true` with `:bk` raises
  `SparseDirectSolver.InvalidValueError`.
* `sds_reanalyze_on_improve::Bool = false`: when MadNLP's iterative refinement rejects a solve,
  redo the analysis on the current values and factorize again, at most once per factorization
  (as `cudss_reanalyze_on_improve` for cuDSS).
* `sds_analysis_each_factorization::Bool = false`: redo the analysis at every factorization, so
  that the matching always sees the current values (as `cudss_analysis_each_factorization`).

`nothing` keeps the default of SparseDirectSolver. The KKT system sets `n_primal` and
`n_dual`, the sizes of the primal and dual blocks.
"""
MadCore.@kwdef mutable struct SDSSolverOptions <: MadCore.AbstractOptions
    sds_factorization::Symbol = :ldl
    sds_pivoting::Symbol = :none
    sds_matching::String = "none"
    sds_deferred_analysis::Bool = false
    sds_pivot_threshold::Union{Nothing, Float64} = nothing
    sds_pivot_epsilon::Union{Nothing, Float64} = nothing
    sds_pivot_sign::Symbol = :block
    sds_matching_scaling::Bool = true
    sds_matching_shift::Float64 = 0.0
    sds_ir::Int = 0
    sds_reordering::String = "algo4"
    sds_tuning::Union{Nothing, SDS.SDSTuning} = nothing
    sds_user_perm::Union{Nothing, Vector{Int}} = nothing
    sds_fused::Union{Nothing, Bool} = nothing
    sds_reanalyze_on_improve::Bool = false
    sds_analysis_each_factorization::Bool = false
    n_primal::Int = -1
    n_dual::Int = 0
end

mutable struct SDSState{T, K <: SDS.KKTSolver, M} <: MadCore.AbstractLinearSolver{T}
    inner::K
    csc::M
    improved::Bool          # improve! ran since the last factorize!
    reanalysis_cnt::Int
    opt::SDSSolverOptions
    logger::MadCore.MadNLPLogger
end

# `csc` is the lower triangle of the KKT matrix in compressed columns, which SparseDirectSolver
# reads as the upper triangle in compressed rows. A host `SparseMatrixCSC` goes through
# `csr_of_transpose`, which records the transpose, so its view stays `'L'`.
_kkt_solver(csc::SparseMatrixCSC; kwargs...) = SDS.KKTSolver(SDS.csr_of_transpose(csc), 'L'; kwargs...)
_kkt_solver(csc; kwargs...) = SDS.KKTSolver(csc.colPtr, csc.rowVal, csc.nzVal, 'U'; kwargs...)

# SparseDirectSolver's `pivot_sign`: ±1 the block's sign for every replaced pivot, ±2 for a zero pivot only
_pivot_sign(s::Symbol, n_primal, n) = s === :keep ? nothing :
    (k = s === :block ? Int8(1) : Int8(2); vcat(fill(k, n_primal), fill(-k, n - n_primal)))

function SDSState(csc; opt = SDSSolverOptions(), logger = MadCore.MadNLPLogger())
    n = size(csc, 1)
    ldl = opt.sds_factorization === :ldl
    opt.sds_pivot_sign in (:block, :keep, :zero_block) ||
        throw(ArgumentError("sds_pivot_sign is :block, :keep or :zero_block, not $(repr(opt.sds_pivot_sign))"))
    pivots = opt.sds_pivoting === :diagonal || opt.sds_pivoting === :bk
    n_primal = opt.n_primal < 0 ? n : opt.n_primal
    inner = _kkt_solver(
        csc;
        factorization = opt.sds_factorization,
        pivoting = opt.sds_pivoting,
        fused = opt.sds_fused,
        pivot_threshold = pivots ? opt.sds_pivot_threshold : nothing,
        # LDLᵀ options, ignored for Cholesky so that a preset that sets them still allows it
        matching = ldl ? opt.sds_matching : "none",
        matching_scaling = opt.sds_matching_scaling,
        matching_diagonal_shift = ldl ? opt.sds_matching_shift : 0.0,
        # LDLᵀ: the static pivot bound; Cholesky: pivots in [0, ε] are raised to ε (0: such a pivot fails the factorization)
        pivot_epsilon = opt.sds_pivot_epsilon,
        pivot_sign = ldl ? _pivot_sign(opt.sds_pivot_sign, n_primal, n) : nothing,
        ir_n_steps = opt.sds_ir,
        deferred_analysis = opt.sds_deferred_analysis,
        reordering = opt.sds_reordering,
        user_perm = opt.sds_user_perm,
        tuning = opt.sds_tuning,
    )
    return SDSState{eltype(MadCore.nonzeros(csc)), typeof(inner), typeof(csc)}(inner, csc, false, 0, opt, logger)
end

function MadCore.factorize!(M::SDSState)
    if M.opt.sds_analysis_each_factorization
        SDS.analyze!(M.inner)
    else
        SDS.factorize!(M.inner)
    end
    M.improved = false
    return M
end

function MadCore.solve_linear_system!(M::SDSState, xb)
    SDS.solve!(M.inner, xb)
    return xb
end

MadCore.is_factorized(M::SDSState) = SDS.getparam(M.inner, "info") == 0
MadCore.is_inertia(::SDSState) = true
# A failed factorization is reported with the dummy inertia of the cuDSS binding, so that the
# interior-point method regularizes and factorizes again.
function MadCore.inertia(M::SDSState)
    n = size(M.csc, 1)
    if M.opt.sds_factorization === :ldl
        return MadCore.is_factorized(M) ? SDS.inertia(M.inner) : (0, 1, n)
    else
        return MadCore.is_factorized(M) ? (n, 0, 0) : (n - 2, 1, 1)
    end
end
function MadCore.improve!(M::SDSState)
    (M.opt.sds_reanalyze_on_improve && !M.improved) || return false
    M.improved = true
    M.reanalysis_cnt += 1
    MadCore.@notice(M.logger, "SparseDirectSolver: analysis redone after a rejected solve ($(M.reanalysis_cnt) so far)")
    SDS.analyze!(M.inner)
    return true
end
function MadCore.introduce(M::SDSState)
    pipeline = SDS.pipeline(M.inner) === :fused ? "fused" : "stock"
    return "SparseDirectSolver.jl ($(M.opt.sds_factorization), $(pipeline) pipeline)"
end

MadCore.default_options(::Type{SDSState}) = SDSSolverOptions()
MadCore.set_permutation!(opt::SDSSolverOptions, perm) = (opt.sds_user_perm = perm; opt)
MadCore.input_type(::Type{SDSState}) = :csc
MadCore.is_supported(::Type{SDSState}, ::Type{T}) where {T <: Union{Float32, Float64}} = true

MadCore.solver_type(::Type{MadCore.SDSSolver}) = SDSState

end
