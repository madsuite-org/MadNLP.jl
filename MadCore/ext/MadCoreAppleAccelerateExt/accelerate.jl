import MadCore
import AppleAccelerate as AA
using LinearAlgebra: Symmetric, issuccess
using SparseArrays: SparseMatrixCSC, nzrange, rowvals
for name in MadCore.defined_names(MadCore)
    @eval import MadCore: $name
end

"""
    AccelerateOptions

Options of [`AccelerateSolver`](@ref), with the enumerations of AppleAccelerate:

- `accelerate_factorization`: `SparseFactorizationLDLTTPP` (threshold partial pivoting, the
  only LDLᵀ with an inertia), `SparseFactorizationLDLTSBK`, `SparseFactorizationLDLTUnpivoted`
  or `SparseFactorizationCholesky`, the default on the condensed system
  (`SparseCondensedKKTSystem`), which is positive definite.
- `accelerate_order`: `SparseOrderDefault`, `SparseOrderAMD` or `SparseOrderMetis`.
- `accelerate_scaling`: `SparseScalingUser` (no scaling, the fastest on PGLib),
  `SparseScalingDefault` or `SparseScalingEquilibriationInf`.
- `accelerate_pivtol`, `accelerate_pivtolmax`: initial and largest relative pivot threshold.
- `accelerate_zero_tolerance`: pivots smaller in absolute value are zero.
- `accelerate_user_perm`: the pivot order, as `SparseOrderUser` instead of
  `accelerate_order`: row and column `i` of the factorized matrix are row and column
  `accelerate_user_perm[i]` (see [`MadCore.set_permutation!`](@ref)).
"""
@kwdef mutable struct AccelerateOptions <: AbstractOptions
    accelerate_factorization::AA.SparseFactorization_t = AA.SparseFactorizationLDLTTPP
    accelerate_order::AA.SparseOrder_t = AA.SparseOrderDefault
    accelerate_scaling::AA.SparseScaling_t = AA.SparseScalingUser
    accelerate_pivtol::Float64 = 1.0e-4
    accelerate_pivtolmax::Float64 = 1.0e-1
    accelerate_zero_tolerance::Float64 = 1.0e-20
    accelerate_user_perm::Union{Nothing, Vector{Int}} = nothing
end

mutable struct AccelerateState{T, Ti} <: AbstractLinearSolver{T}
    tril::SparseMatrixCSC{T, Ti}  # MadNLP writes the values here, which the factorization shares
    fact::AA.AAFactorization{T}
    workspace::Vector{UInt8}      # for allocation-free solves
    pivtol::Float64               # raised by improve!
    opt::AccelerateOptions
    logger::MadNLPLogger
end

function AccelerateState(tril::SparseMatrixCSC{T, Ti}; opt = AccelerateOptions(), logger = MadNLPLogger()) where {T, Ti}
    0 <= opt.accelerate_pivtol <= opt.accelerate_pivtolmax <= 0.5 || throw(
        ArgumentError(
            "AccelerateSolver needs 0 <= accelerate_pivtol <= accelerate_pivtolmax <= 0.5"
        )
    )
    # libSparse reads only the lower triangle, so entries above the diagonal would be
    # dropped without notice (checked once, here, on the structure: the values are
    # written later, and istril would skip the stored zeros)
    all(j -> all(>=(j), view(rowvals(tril), nzrange(tril, j))), axes(tril, 2)) ||
        throw(ArgumentError("AccelerateSolver needs a lower-triangular matrix"))
    return AccelerateState{T, Ti}(tril, _unfactored(tril), UInt8[], opt.accelerate_pivtol, opt, logger)
end

# copy_values = false: libSparse reads the values of tril, so factorize! copies nothing
_unfactored(tril) = AA.AAFactorization(AA.AASparseMatrix(Symmetric(tril, :L); copy_values = false))

# the ordering of the first factorization: the user's pivot order, or accelerate_order
_ordering(opt::AccelerateOptions) = opt.accelerate_user_perm === nothing ?
    (; order = opt.accelerate_order) : (; perm = opt.accelerate_user_perm)

# The first factorization is symbolic and numeric; the next ones reuse the symbolic one.
# refactor! applies a pivot threshold raised by improve!, and recovers from a failed
# factorization.
function factorize!(M::AccelerateState)
    options = (; pivot_tolerance = M.pivtol, zero_tolerance = M.opt.accelerate_zero_tolerance, check = false)
    if !AA.is_factored(M.fact)
        AA.factor!(
            M.fact, M.opt.accelerate_factorization;
            _ordering(M.opt)..., scaling = M.opt.accelerate_scaling, options...,
        )
    else
        AA.refactor!(M.fact; options...)
    end
    is_factorized(M) || @debug(M.logger, "Accelerate factorization failed")
    return M
end

# One right-hand side or several, solved together. The workspace only grows, so that
# solves with as many right-hand sides as before allocate nothing.
function solve_linear_system!(M::AccelerateState{T}, rhs::StridedVecOrMat{T}) where {T}
    # After a failure, the same rhs enters the primal-dual regularization.
    is_factorized(M) || return rhs
    need = AA.solve_workspace_size(M.fact, size(rhs, 2))
    length(M.workspace) < need && resize!(M.workspace, need)
    AA.solve!(M.fact, rhs, M.workspace)
    return rhs
end

is_factorized(M::AccelerateState) = issuccess(M.fact)
const _TPP = (AA.SparseFactorizationLDLT, AA.SparseFactorizationLDLTTPP) # LDLT is TPP
is_inertia(M::AccelerateState) = AA.has_inertia(M.opt.accelerate_factorization)
function inertia(M::AccelerateState)
    n = size(M.tril, 1)
    is_factorized(M) || return (0, n, 0)
    # a successful Cholesky factorization has the inertia (n, 0, 0)
    is_inertia(M) || throw(InertiaException())
    i = AA.inertia(M.fact)
    return (i.positive, i.zero, i.negative)
end

# As for the HSL solvers, the new threshold applies from the next factorization.
function improve!(M::AccelerateState)
    # only the threshold partial pivoting LDLᵀ uses the pivot threshold
    M.opt.accelerate_factorization in _TPP || return false
    M.pivtol == M.opt.accelerate_pivtolmax && return false
    # from no threshold, the default one: a power of zero would stay zero
    M.pivtol = min(M.opt.accelerate_pivtolmax, M.pivtol == 0 ? 1.0e-4 : M.pivtol^0.75)
    @debug(M.logger, "improved quality: pivtol = $(M.pivtol)")
    return true
end

# Undo improve!: the next refactorization applies the first pivot threshold again. With
# reanalyze, the next factorization is a first one, symbolic and numeric.
function reset!(M::AccelerateState; reanalyze::Bool = false)
    M.pivtol = M.opt.accelerate_pivtol
    reanalyze && (M.fact = _unfactored(M.tril))
    return M
end

introduce(M::AccelerateState) = "Apple Accelerate ($(M.opt.accelerate_factorization))"

MadCore.default_options(::Type{AccelerateState}) = AccelerateOptions()
MadCore.default_options(
    ::MadCore.AbstractNLPModel, ::Type{MadCore.SparseCondensedKKTSystem}, ::Type{MadCore.AccelerateSolver},
) = AccelerateOptions(accelerate_factorization = AA.SparseFactorizationCholesky)
MadCore.set_permutation!(opt::AccelerateOptions, perm) = (opt.accelerate_user_perm = perm; opt)
MadCore.input_type(::Type{AccelerateState}) = :csc
MadCore.is_supported(::Type{AccelerateState}, ::Type{T}) where {T <: AbstractFloat} = T in (Float32, Float64)
MadCore.solver_type(::Type{MadCore.AccelerateSolver}) = AccelerateState
