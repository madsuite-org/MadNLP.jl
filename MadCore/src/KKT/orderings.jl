# Fill-reducing orderings of the matrix a sparse KKT system hands to its linear solver,
# computed on the host (see LinearSolvers/ordering.jl).

"""
    AbstractOrdering

Symmetric fill-reducing permutation `P A Pᵀ` of the matrix a sparse KKT system factorizes,
set with the option `kkt_ordering`. The permutation is computed once on the host, from the
pattern of the KKT matrix, and replaces the ordering of the linear solver, which receives it
through its user-permutation interface (see [`set_permutation!`](@ref)) and factorizes the
KKT matrix in that order. A linear solver without such an interface supports only
`DefaultOrdering`.

Available orderings: [`DefaultOrdering`](@ref) (the linear solver orders the matrix itself),
[`MetisOrdering`](@ref) (with Metis loaded) and [`AMDOrdering`](@ref) (with AMD loaded).
"""
abstract type AbstractOrdering end

"""
    DefaultOrdering()

No ordering at the KKT level: the linear solver factorizes the KKT matrix as assembled, with
its own fill-reducing ordering.
"""
struct DefaultOrdering <: AbstractOrdering end

"""
    MetisOrdering()

Nested dissection of METIS. Implemented in the extension loaded by `Metis`.
"""
struct MetisOrdering <: AbstractOrdering end

"""
    AMDOrdering()

Approximate minimum degree ordering of AMD. Implemented in the extension loaded by `AMD`.
"""
struct AMDOrdering <: AbstractOrdering end

"""
    PrimalFirstOrdering()

Constrained approximate minimum degree ordering (CAMD) that eliminates every primal row and
column of the augmented system before any constraint row. An `LDLᵀ` factorization in this order
has no pivot of the size of the dual shift (a constraint row eliminated before its variables has
the pivot `-δ`), so `L|D|Lᵀ` is a good positive definite preconditioner for MINRES-type
refinement. The KKT system fills in the number of primal rows. Implemented in the extension
loaded by `SuiteSparse`.
"""
struct PrimalFirstOrdering <: AbstractOrdering
    n_primal::Int
end
PrimalFirstOrdering() = PrimalFirstOrdering(-1)
backend_package(::Type{PrimalFirstOrdering}) = "SuiteSparse"

"""
    MatchedPairOrdering()

Approximate minimum degree ordering (CAMD without constraints) of the augmented system in
which each constraint row is matched to one of its primal rows and the pair is ordered as one
node, the primal row first. No constraint row is then eliminated before all of its variables,
so an `LDLᵀ` factorization with 1×1 pivots has no pivot of the size of the dual shift, while
the fill stays close to that of an ordering of the whole matrix. Constraint rows left
unmatched (a maximum matching of the pattern) are ordered on their own. The KKT system fills
in the number of primal rows. Implemented in the extension loaded by `SuiteSparse`.
"""
struct MatchedPairOrdering <: AbstractOrdering
    n_primal::Int
end
MatchedPairOrdering() = MatchedPairOrdering(-1)
backend_package(::Type{MatchedPairOrdering}) = "SuiteSparse"

# Orderings that need the number of primal rows receive it from the KKT system.
with_primal_count(o::AbstractOrdering, n_primal) = o
with_primal_count(o::PrimalFirstOrdering, n_primal) = o.n_primal < 0 ? PrimalFirstOrdering(n_primal) : o
with_primal_count(o::MatchedPairOrdering, n_primal) = o.n_primal < 0 ? MatchedPairOrdering(n_primal) : o

backend_package(::Type{MetisOrdering}) = "Metis"
backend_package(::Type{AMDOrdering}) = "AMD"

"""
    ordering_permutation(ordering::AbstractOrdering, A::SparseMatrixCSC) -> Vector{Int}

Return the permutation `perm` of the symmetric matrix whose lower triangle is `A`: row and
column `i` of the permuted matrix are row and column `perm[i]` of the original, so `perm[i]`
is the `i`-th pivot. Only the pattern of `A` is read. The methods of `MetisOrdering` and
`AMDOrdering` are defined in the extensions loaded by Metis and AMD.
"""
function ordering_permutation end

ordering_permutation(::DefaultOrdering, A::SparseMatrixCSC) = collect(1:size(A, 1))
