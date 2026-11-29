# A linear solver for an augmented KKT matrix whose dual block is diagonal and negative definite (the matrix
# `SparseKKTSystem` hands over under `ShiftedPreset`: Ruiz-scaled, with the dual shift on the dual block): it
# eliminates the dual block and factorizes the condensed primal block with a Cholesky solver.

"""
    CondensingCholeskySolver

Linear solver for the augmented matrix

```math
K = \\begin{bmatrix} A & B^\\top \\\\ B & -G \\end{bmatrix}, \\qquad G \\text{ diagonal}, \\; G > 0,
```

(primal block `A`, the first `n_primal` rows; dual block `-G`, the last `n_dual` rows, which must be diagonal):
it factorizes the condensed matrix ``P = A + B^\\top G^{-1} B`` with the Cholesky solver `cc_linear_solver`
(`nothing`: cuDSS on CUDA, CHOLMOD on the CPU) and solves by block elimination,
``P x_p = b_p + B^\\top G^{-1} b_d``, ``x_d = G^{-1} (B x_p - b_d)``. A successful Cholesky factorization
reports the inertia `(n_primal, 0, n_dual)`; a failed one, a wrong inertia with no zero eigenvalue, on which the
interior-point method perturbs the Hessian. A dual diagonal entry that is not negative fails the factorization.

Under `ShiftedPreset` (`kkt_system = SparseKKTSystem`, `kkt_scaler = RuizScaler()`, `dual_shift > 0`) it
condenses the scaled, shifted augmented matrix: the scaling is that of the augmented system and the dual shift
is the uniform one of the preset.
"""
struct CondensingCholeskySolver end

@kwdef mutable struct CondensingCholeskyOptions <: AbstractOptions
    cc_linear_solver::Any = nothing
    n_primal::Int = -1
    n_dual::Int = 0
end

mutable struct CondensingCholeskyState{T, MT, VT, VI, LS} <: AbstractLinearSolver{T}
    A::MT          # the augmented matrix (lower triangle, CSC), read only
    P::MT          # the condensed primal block (lower triangle, CSC), factorized by `inner`
    B::MT          # the dual-primal block of A (n_dual × n_primal, CSC), values gathered from A
    S::MT          # sums the terms into the nonzeros of P (nnz(P) × nterms, CSC of ones)
    inner::LS
    np::Int
    nd::Int
    q1::VI         # term t: A[q1[t]] (a primal entry) or A[q1[t]] * A[q2[t]] / g (a product through a dual row)
    q2::VI
    qd::VI         # nonzero of the dual diagonal entry of the term's row (0: a primal entry)
    nprim::Int     # the first `nprim` terms are primal entries, the rest products
    bmap::VI       # nonzero of A of each nonzero of B
    gdiag::VI      # nonzero of A of each dual diagonal entry
    terms::VT
    g::VT          # G (the negated dual diagonal)
    wp::VT
    wd::VT
    ok::Bool       # the last factorization: every G > 0 and the Cholesky factorization succeeded
    logger::MadNLPLogger
end

default_options(::Type{CondensingCholeskySolver}) = CondensingCholeskyOptions()
input_type(::Type{CondensingCholeskySolver}) = :csc
is_supported(::Type{CondensingCholeskySolver}, ::Type{T}) where {T <: AbstractFloat} = T <: Union{Float32, Float64}

# the Cholesky solver of the condensed matrix and its options
_cc_default_solver(::SparseMatrixCSC) = CHOLMODSolver
_cc_default_solver(::AbstractSparseMatrix) = CUDSSSolver
function _cc_cholesky_options(ls)
    o = default_options(ls)
    hasproperty(o, :cudss_algorithm) && (o.cudss_algorithm = CHOLESKY; o.cudss_pivot_epsilon = 0.0;
                                         o.cudss_pivoting = false; o.cudss_matching = false; o.cudss_deferred_analysis = true)
    hasproperty(o, :sds_factorization) && (o.sds_factorization = :cholesky; o.sds_pivot_epsilon = 0.0;
                                           o.sds_deferred_analysis = true)
    hasproperty(o, :cholmod_algorithm) && (o.cholmod_algorithm = CHOLESKY)
    return o
end

function create_linear_solver(::Type{CondensingCholeskySolver}, A; opt = CondensingCholeskyOptions(), logger = MadNLPLogger())
    T = eltype(nonzeros(A))
    n = size(A, 1)
    np = opt.n_primal < 0 ? n : opt.n_primal
    nd = n - np
    nd == opt.n_dual || opt.n_primal < 0 || error(logger, "CondensingCholeskySolver: n_primal + n_dual != size of the matrix")
    H = SparseMatrixCSC{T, Int}(SparseMatrixCSC(A))
    # classify the nonzeros of the lower triangle: primal-primal, dual-primal (B), dual diagonal (G)
    pp_r, pp_c, pp_q = Int[], Int[], Int[]
    b_r, b_c, b_q = Int[], Int[], Int[]
    gdiag = zeros(Int, nd)
    for j in 1:n, q in H.colptr[j]:(H.colptr[j + 1] - 1)
        i = H.rowval[q]
        i >= j || error(logger, "CondensingCholeskySolver: the matrix must be the lower triangle")
        if j <= np
            if i <= np
                push!(pp_r, i); push!(pp_c, j); push!(pp_q, q)
            else
                push!(b_r, i - np); push!(b_c, j); push!(b_q, q)
            end
        else
            i == j || error(logger, "CondensingCholeskySolver: the dual block must be diagonal (entry ($i, $j))")
            gdiag[j - np] = q
        end
    end
    any(iszero, gdiag) && error(logger, "CondensingCholeskySolver: every dual diagonal entry must be in the pattern")
    # the terms of P: each primal entry, and for each dual row k each pair (j1 ≥ j2) of its primal columns
    rows_by_dual = [Int[] for _ in 1:nd]    # positions in b_* of the entries of dual row k
    for t in eachindex(b_r)
        push!(rows_by_dual[b_r[t]], t)
    end
    tr, tc = copy(pp_r), copy(pp_c)
    q1, q2, qd = copy(pp_q), zeros(Int, length(pp_q)), zeros(Int, length(pp_q))
    for k in 1:nd, a in rows_by_dual[k], b in rows_by_dual[k]
        j1, j2 = b_c[a], b_c[b]
        j1 >= j2 || continue
        push!(tr, j1); push!(tc, j2); push!(q1, b_q[a]); push!(q2, b_q[b]); push!(qd, gdiag[k])
    end
    nterms = length(tr)
    # the pattern of P (lower triangle, every diagonal entry present for the Cholesky solver) and the term -> nonzero map
    Pp = sparse(vcat(tr, 1:np), vcat(tc, 1:np), ones(T, nterms + np), np, np)
    pos = Dict{Tuple{Int, Int}, Int}()
    for j in 1:np, q in Pp.colptr[j]:(Pp.colptr[j + 1] - 1)
        pos[(Pp.rowval[q], j)] = q
    end
    Srow = [pos[(tr[t], tc[t])] for t in 1:nterms]
    Sh = sparse(Srow, collect(1:nterms), ones(T, nterms), nnz(Pp), nterms)
    Bh = sparse(b_r, b_c, collect(1:length(b_q)), nd, np)  # nzval: positions in b_q, to build bmap in CSC order
    bmap = b_q[Int.(nonzeros(Bh))]
    dv(v) = device_array(A, v)
    Ti = eltype(rowvals(A))
    mk(M) = _get_sparse_csc(size(M), dv(Ti.(M.colptr)), dv(Ti.(M.rowval)), dv(T.(nonzeros(M))))
    P = _get_sparse_csc((np, np), dv(Ti.(Pp.colptr)), dv(Ti.(Pp.rowval)), dv(zeros(T, nnz(Pp))))
    B = _get_sparse_csc((nd, np), dv(Ti.(Bh.colptr)), dv(Ti.(Bh.rowval)), dv(zeros(T, nnz(Bh))))
    S = mk(Sh)
    ls = something(opt.cc_linear_solver, _cc_default_solver(A))
    inner = create_linear_solver(ls, P; opt = _cc_cholesky_options(ls), logger)
    iv(v) = dv(Ti.(v))
    vq1 = iv(q1)
    terms = dv(zeros(T, nterms))
    return CondensingCholeskyState{T, typeof(A), typeof(terms), typeof(vq1), typeof(inner)}(
        A, P, B, S, inner, np, nd, vq1, iv(max.(q2, 1)), iv(max.(qd, 1)), length(pp_q), iv(bmap), iv(gdiag),
        terms, dv(zeros(T, nd)), dv(zeros(T, np)), dv(zeros(T, nd)), false, logger,
    )
end

function factorize!(M::CondensingCholeskyState{T}) where {T}
    nz = nonzeros(M.A)
    M.g .= .-view(nz, M.gdiag)
    if any(<=(zero(T)), M.g)
        M.ok = false
        return M
    end
    k = M.nprim
    view(M.terms, 1:k) .= view(nz, view(M.q1, 1:k))
    r = (k + 1):length(M.terms)
    view(M.terms, r) .= view(nz, view(M.q1, r)) .* view(nz, view(M.q2, r)) ./ (.-view(nz, view(M.qd, r)))
    mul!(nonzeros(M.P), M.S, M.terms)
    nonzeros(M.B) .= view(nz, M.bmap)
    factorize!(M.inner)
    pos, _, _ = inertia(M.inner)
    M.ok = pos == M.np
    return M
end

function solve_linear_system!(M::CondensingCholeskyState, b::AbstractVector)
    np, nd = M.np, M.nd
    copyto!(M.wp, 1, b, 1, np)
    copyto!(M.wd, 1, b, np + 1, nd)
    M.wd ./= M.g                                   # G⁻¹ b_d
    mul!(M.wp, transpose(M.B), M.wd, true, true)   # b_p + Bᵀ G⁻¹ b_d
    solve_linear_system!(M.inner, M.wp)            # x_p
    copyto!(M.wd, 1, b, np + 1, nd)
    mul!(M.wd, M.B, M.wp, true, -one(eltype(M.wd))) # B x_p - b_d
    M.wd ./= M.g
    copyto!(b, 1, M.wp, 1, np)
    copyto!(b, np + 1, M.wd, 1, nd)
    return b
end

is_inertia(::CondensingCholeskyState) = true
inertia(M::CondensingCholeskyState) = M.ok ? (M.np, 0, M.nd) : (M.np - 1, 0, M.nd + 1)
is_factorized(M::CondensingCholeskyState) = M.ok
improve!(M::CondensingCholeskyState) = false
introduce(M::CondensingCholeskyState) = "condensing Cholesky ($(introduce(M.inner)))"
