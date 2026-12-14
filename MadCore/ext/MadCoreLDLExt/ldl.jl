@kwdef mutable struct LDLFactorizationsOptions <: AbstractOptions
    # the pivot order, the permutation P of LDLFactorizations instead of its AMD ordering:
    # row and column i of the factorized matrix are row and column ldl_user_perm[i]
    ldl_user_perm::Union{Nothing, Vector{Int}} = nothing
end
const LDLF = LDLFactorizations

# `F` is the full factorization type. `LDLFactorization{T, Int32}` alone leaves two type
# parameters open, so calls on the field would be dispatched at run time.
mutable struct LDLState{T, F <: LDLF.LDLFactorization{T, Int32}} <: AbstractLinearSolver{T}
    inner::F
    tril::SparseMatrixCSC{T,Int32}
    full::SparseMatrixCSC{T,Int32}
    tril_to_full_view::SubVector{T,Vector{T},Vector{Int}}
    opt::LDLFactorizationsOptions
    logger::MadNLPLogger
end

function LDLState(
    tril::SparseMatrixCSC{T};
    opt=LDLFactorizationsOptions(), logger=MadNLPLogger(),
) where T
    # TODO: convert tril to triu, not full
    full, tril_to_full_view = get_tril_to_full(T,tril)

    perm = opt.ldl_user_perm   # a local, so that the `nothing` check narrows its type
    # Convert the permutation to Int32, the index type of LDLFactorizations' own ordering,
    # so that both branches return the same factorization type.
    inner = perm === nothing ? LDLF.ldl(full) : LDLF.ldl(full; P = convert(Vector{Int32}, perm))
    return LDLState(inner, tril, full, tril_to_full_view, opt, logger)
end

function factorize!(M::LDLState)
    M.full.nzval .= M.tril_to_full_view
    LDLF.ldl_factorize!(M.full, M.inner)
    return M
end

function solve_linear_system!(M::LDLState{T},rhs::Vector{T}) where T
    # If the factorization failed, we return the same
    # rhs to enter into a primal-dual regularization phase.
    LDLF.factorized(M.inner) && ldiv!(M.inner, rhs)
    return rhs
end

is_inertia(::LDLState) = true
function inertia(M::LDLState)
    (m, n) = size(M.tril)
    LDLF.factorized(M.inner) || return (0, n, 0)
    (pos, zero, neg) = (0, 0, 0)
    # The pivots, read from the field. `M.inner.D` goes through
    # `Base.getproperty(::LDLFactorization, ::Symbol)` in LDLFactorizations.jl, which returns a
    # different type for each property name; it is not inferred even though the type of `M.inner`
    # is known, and `juliac --trim=safe` rejects the comparisons below (Julia 1.14).
    D = getfield(M.inner, :d)
    for i=1:n
        d = D[i]
        if d > 0
            pos += 1
        elseif d == 0
            zero += 1
        else
            neg += 1
        end
    end
    return pos, zero, neg
end
input_type(::Type{LDLState}) = :csc
default_options(::Type{LDLState}) = LDLFactorizationsOptions()
MadCore.set_permutation!(opt::LDLFactorizationsOptions, perm) = (opt.ldl_user_perm = perm; opt)

function improve!(M::LDLState)
    return false
end
introduce(::LDLState) = "LDLFactorizations v$(pkgversion(LDLF))"
is_supported(::Type{LDLState},::Type{T}) where T <: AbstractFloat = true
is_factorized(M::LDLState) = LDLF.factorized(M.inner)
