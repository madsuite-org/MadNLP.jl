#=
    Equilibration of a sparse matrix in coordinate format: factors Dr, Dc such that the
    rows and the columns of Dr A Dc have entries of magnitude close to one.
=#

"""
    equilibration_factors(rows, cols, vals, m, n; method = :ruiz, max_iter = 20, tol = 1e-3, scale_cols = true, pow2 = true)

Return the factors `(Dr, Dc)` of the equilibration of the `m × n` matrix `A` with the nonzero
`vals[k]` at row `rows[k]` and column `cols[k]`. The rows and columns of `Dr A Dc` have entries
of magnitude close to one.

Methods:
- `:ruiz`: Ruiz's equilibration. Each sweep divides every row and column by the square root
  of its ∞-norm, until all the norms are within `tol` of one or after `max_iter` sweeps.
- `:geomean`: geometric-mean scaling, as in the presolve of linear programs. Each sweep
  divides every row, then every column, by `sqrt(min |a| · max |a|)` over its nonzeros. It
  stops when no factor of a sweep differs from one by more than `tol`, or after `max_iter`
  sweeps.
- `:geomean_ruiz`: `:geomean`, then `:ruiz` on the result, as in the presolve of linear
  programs: the geometric mean balances the entries, and Ruiz brings the norms to one.

With `scale_cols = false`, `Dc` stays one. With `pow2 = true`, the factors are rounded to
powers of two at the end, so that scaling and unscaling are exact in floating point.

Zero, infinite and `NaN` entries are left out of the norms. An empty row or column, with no
other entries, keeps a unit factor.

The factors are computed on the host, from a copy of the data, and returned as `Vector`s
of the element type of `vals`. They are computed once per problem.
"""
function equilibration_factors(
    rows,
    cols,
    vals::AbstractVector{T},
    m::Integer,
    n::Integer;
    method::Symbol = :ruiz,
    max_iter::Integer = 20,
    tol = 1e-3,
    scale_cols::Bool = true,
    pow2::Bool = true,
) where {T}
    method in (:ruiz, :geomean, :geomean_ruiz) ||
        throw(ArgumentError("unknown equilibration method $method: use :ruiz, :geomean or :geomean_ruiz"))
    I = Array(rows)
    J = Array(cols)
    # magnitudes of the entries; those left out of the norms are set to zero
    a = map(v -> (isfinite(v) && !iszero(v)) ? abs(v) : zero(T), Array(vals))
    keep = findall(!iszero, a)
    I, J, a = I[keep], J[keep], a[keep]
    Dr = ones(T, m)
    Dc = ones(T, n)
    tol = T(tol)
    # both sweeps update the magnitudes `a` in place, so `:geomean_ruiz` chains them
    method in (:geomean, :geomean_ruiz) && _geomean!(Dr, Dc, I, J, a, max_iter, tol, scale_cols)
    method in (:ruiz, :geomean_ruiz) && _ruiz!(Dr, Dc, I, J, a, max_iter, tol, scale_cols)
    if pow2
        Dr .= _pow2.(Dr)
        Dc .= _pow2.(Dc)
    end
    return Dr, Dc
end

_pow2(x::T) where {T} = T(exp2(round(log2(x))))

# ∞-norms of the rows and the columns of the matrix with entries `a` (all positive)
function _max_norms!(rnorm, cnorm, I, J, a)
    fill!(rnorm, zero(eltype(rnorm)))
    fill!(cnorm, zero(eltype(cnorm)))
    @inbounds for k in eachindex(a)
        rnorm[I[k]] = max(rnorm[I[k]], a[k])
        cnorm[J[k]] = max(cnorm[J[k]], a[k])
    end
    return
end

# 1 / sqrt(norm), and 1 for an empty row or column
_inv_sqrt(x::T) where {T} = iszero(x) ? one(T) : inv(sqrt(x))

function _ruiz!(Dr, Dc, I, J, a, max_iter, tol, scale_cols)
    T = eltype(a)
    rnorm = similar(Dr)
    cnorm = similar(Dc)
    near_one(x) = iszero(x) || abs(one(T) - x) <= tol
    for _ in 1:max_iter
        _max_norms!(rnorm, cnorm, I, J, a)
        all(near_one, rnorm) && (!scale_cols || all(near_one, cnorm)) && break
        rnorm .= _inv_sqrt.(rnorm)
        if scale_cols
            cnorm .= _inv_sqrt.(cnorm)
        else
            fill!(cnorm, one(T))
        end
        Dr .*= rnorm
        Dc .*= cnorm
        @inbounds for k in eachindex(a)
            a[k] *= rnorm[I[k]] * cnorm[J[k]]
        end
    end
    return
end

# per row (by = I) or column (by = J): 1 / sqrt(min |a| · max |a|), and 1 when empty
function _geomean_factors!(f, by, a)
    T = eltype(a)
    lo = fill!(similar(f), T(Inf))
    hi = fill!(similar(f), zero(T))
    @inbounds for k in eachindex(a)
        i = by[k]
        lo[i] = min(lo[i], a[k])
        hi[i] = max(hi[i], a[k])
    end
    f .= ifelse.(iszero.(hi), one(T), inv.(sqrt.(lo .* hi)))
    return f
end

function _geomean!(Dr, Dc, I, J, a, max_iter, tol, scale_cols)
    T = eltype(a)
    r = similar(Dr)
    c = similar(Dc)
    near_one(x) = abs(one(T) - x) <= tol
    for _ in 1:max_iter
        _geomean_factors!(r, I, a)
        Dr .*= r
        @inbounds for k in eachindex(a)
            a[k] *= r[I[k]]
        end
        done = all(near_one, r)
        if scale_cols
            _geomean_factors!(c, J, a)
            Dc .*= c
            @inbounds for k in eachindex(a)
                a[k] *= c[J[k]]
            end
            done &= all(near_one, c)
        end
        done && break
    end
    return
end
