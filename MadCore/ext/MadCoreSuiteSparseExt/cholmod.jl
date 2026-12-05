using SparseArrays: nnz, sparse
using SparseArrays.LibSuiteSparse: cholmod_dense, cholmod_factor_struct, cholmod_solve2,
    cholmod_l_solve2, cholmod_free_dense, cholmod_l_free_dense, CHOLMOD_NATURAL

@kwdef mutable struct CHOLMODOptions <: AbstractOptions
    cholmod_algorithm::LinearFactorization = CHOLESKY
    # With `LDL`, a pivot smaller than this in magnitude is replaced by a pivot of this magnitude
    # instead of ending the factorization. Zero leaves the pivots as they are.
    cholmod_dbound::Float64 = 0.0
    # in `solve_abs_linear_system!`, |D| floored at this fraction of max|D| (0: only eps)
    cholmod_abs_rel_floor::Float64 = 0.0
    # and at this absolute value (a regularization-sized floor, like the first δ_w trial)
    cholmod_abs_floor::Float64 = 0.0
    # the pivot order instead of CHOLMOD's ordering: row and column i of the factorized matrix
    # are row and column cholmod_user_perm[i]
    cholmod_user_perm::Union{Nothing, Vector{Int}} = nothing
end

# `cholmod_analyze` reports the entries of L in `lnz`. Int32 indices must address L, and the
# limit leaves headroom below `typemax(Int32)`.
const CHOLMOD_INT32_MAX_LNZ = typemax(Int32) / 2

mutable struct CHOLMODState{T, Ti} <: AbstractLinearSolver{T}
    inner::CHOLMOD.Factor{Float64, Ti}
    tril::SparseMatrixCSC{T, Int32}
    # The fill-reducing permutation, applied once here so that `cholmod_factorize_p` works
    # on A(perm, perm) directly instead of building a permuted copy at every factorization.
    perm::Vector{Int}
    # The triangle of A(perm, perm) that CHOLMOD factorizes, its values, and where each
    # value comes from in `tril`.
    A::CHOLMOD.Sparse{Float64, Ti}
    Ax::Vector{Float64}
    tril_to_permuted_view::SubVector{T,Vector{T},Vector{Int}}
    # The right-hand side and the buffers of `cholmod_solve2`, which CHOLMOD allocates on
    # the first solve and reuses afterwards.
    B::CHOLMOD.Dense{Float64}
    Bx::Vector{Float64}
    X::Base.RefValue{Ptr{cholmod_dense}}
    Y::Base.RefValue{Ptr{cholmod_dense}}
    E::Base.RefValue{Ptr{cholmod_dense}}

    d::Vector{Float64}
    # |D|⁻¹ of the current LDL factorization, for `solve_abs_linear_system!`, read from the
    # factor on the first such solve after each factorization. A pivot k smaller than
    # `ABS_PAIR_TOL` in magnitude forms a 2×2 block with the later pivot j of its largest
    # multiplier: pair[k] = j (0 for a 1×1 pivot, -1 for the second pivot of a block), pl[k] the
    # multiplier L[j, k], and (invabsd[k], pa12[k], invabsd[j]) the entries of |B|⁻¹.
    invabsd::Vector{Float64}
    pair::Vector{Int}
    pl::Vector{Float64}
    pa12::Vector{Float64}
    # the entries of |B|^{-1/2} in the same layout, for the split solves
    hdiag::Vector{Float64}
    h12::Vector{Float64}
    invabsd_valid::Bool

    opt::CHOLMODOptions
    logger::MadNLPLogger
end

_cholmod_solve2(::Type{Int32}, args...) = cholmod_solve2(args...)
_cholmod_solve2(::Type{Int64}, args...) = cholmod_l_solve2(args...)
_cholmod_free_dense(::Type{Int32}, args...) = cholmod_free_dense(args...)
_cholmod_free_dense(::Type{Int64}, args...) = cholmod_l_free_dense(args...)

# Return the fill-reducing permutation of `csc`, or `perm` if given, and the entries of L it gives.
function _cholmod_ordering(::Type{Ti}, csc::SparseMatrixCSC, perm = nothing) where {Ti}
    pattern = SparseMatrixCSC{Float64, Ti}(
        csc.m, csc.n, Vector{Ti}(csc.colptr), Vector{Ti}(csc.rowval), ones(nnz(csc)),
    )
    F = CHOLMOD.symbolic(CHOLMOD.Sparse(pattern, -1); perm)
    lnz = CHOLMOD.getcommon(Ti)[].lnz
    s = unsafe_load(CHOLMOD.typedpointer(F))
    perm = Int.(unsafe_wrap(Array, Ptr{Ti}(s.Perm), csc.n; own = false)) .+ 1
    finalize(F)
    return perm, lnz
end

# Return the upper (`stype = 1`) or lower (`stype = -1`) triangle of csc(perm, perm) and the
# position in `csc` of each of its entries.
function _cholmod_permuted(::Type{Ti}, csc::SparseMatrixCSC, perm, stype) where {Ti}
    iperm = invperm(perm)
    rows, cols = Vector{Ti}(undef, nnz(csc)), Vector{Ti}(undef, nnz(csc))
    for j in 1:csc.n, c in csc.colptr[j]:(csc.colptr[j + 1] - 1)
        pi, pj = iperm[csc.rowval[c]], iperm[j]
        rows[c], cols[c] = stype > 0 ? minmax(pi, pj) : reverse(minmax(pi, pj))
    end
    map = sparse(rows, cols, collect(1:nnz(csc)), csc.n, csc.n)
    A = SparseMatrixCSC{Float64, Ti}(csc.n, csc.n, map.colptr, map.rowval, ones(nnz(csc)))
    return CHOLMOD.Sparse(A, stype), map.nzval
end

function CHOLMODState(
        ::Type{Ti},
        csc::SparseMatrixCSC{T},
        perm,
        opt,
        logger,
    ) where {T, Ti}
    A, tril_to_permuted = _cholmod_permuted(Ti, csc, perm, 1)
    # The Julia wrappers analyze with a given ordering. Marking the factor as naturally
    # ordered makes `cholmod_factorize_p` skip the copy, and `cholmod_solve2` the
    # permutation, which we apply ourselves.
    supernodal = opt.cholmod_algorithm == LDL ? CHOLMOD.CHOLMOD_SIMPLICIAL : CHOLMOD.CHOLMOD_AUTO
    inner = CHOLMOD.@cholmod_param supernodal = supernodal begin
        CHOLMOD.symbolic(A; perm = 1:csc.n, postorder = false)
    end
    L = CHOLMOD.typedpointer(inner)
    ordering = Base.fieldindex(cholmod_factor_struct, :ordering)
    unsafe_store!(
        Ptr{fieldtype(cholmod_factor_struct, ordering)}(L + fieldoffset(cholmod_factor_struct, ordering)),
        CHOLMOD_NATURAL,
    )
    # `cholmod_factorize_p` copies unless it receives triu(A) for the simplicial
    # factorization and tril(A) for the supernodal one.
    if unsafe_load(L).is_super != 0
        A, tril_to_permuted = _cholmod_permuted(Ti, csc, perm, -1)
    end
    s = unsafe_load(CHOLMOD.typedpointer(A))
    Ax = unsafe_wrap(Array, Ptr{Float64}(s.x), nnz(csc); own = false)
    B = CHOLMOD.Dense(zeros(Float64, csc.n))
    Bx = unsafe_wrap(Array, Ptr{Float64}(unsafe_load(pointer(B)).x), csc.n; own = false)
    null() = Ref(Ptr{cholmod_dense}(C_NULL))
    d = Vector{Float64}(undef, csc.n)
    M = CHOLMODState{T, Ti}(
        inner, csc, perm, A, Ax, view(csc.nzval, tril_to_permuted),
        B, Bx, null(), null(), null(), d, Vector{Float64}(undef, csc.n), zeros(Int, csc.n),
        zeros(Float64, csc.n), zeros(Float64, csc.n), zeros(Float64, csc.n), zeros(Float64, csc.n), false, opt, logger,
    )
    return finalizer(_free_solve_buffers!, M)
end

function CHOLMODState(
        csc::SparseMatrixCSC{T};
        opt = CHOLMODOptions(), logger = MadNLPLogger(), max_lnz_int32 = CHOLMOD_INT32_MAX_LNZ,
    ) where {T}
    if opt.cholmod_algorithm == LDL && VERSION <= v"1.9"
        error("[CHOLMOD] Option `cholmod_algorithm=LDL` is not supported for Julia version <= 1.9")
    end

    perm, lnz = _cholmod_ordering(Int32, csc, opt.cholmod_user_perm)
    Ti = lnz > max_lnz_int32 ? Int64 : Int32
    return CHOLMODState(Ti, csc, perm, opt, logger)
end

function _free_solve_buffers!(M::CHOLMODState{T, Ti}) where {T, Ti}
    for buffer in (M.X, M.Y, M.E)
        buffer[] == C_NULL || _cholmod_free_dense(Ti, buffer, CHOLMOD.getcommon(Ti))
    end
    return
end

function factorize!(M::CHOLMODState{T, Ti}) where {T, Ti}
    M.Ax .= M.tril_to_permuted_view
    M.invabsd_valid = false
    # We check the factorization succeeded later in the backsolve
    if M.opt.cholmod_algorithm == LDL
        # `CHOLMOD.ldlt!` converts the symbolic factor first, which makes CHOLMOD allocate
        # about 2.5 times the size of L at the first factorization.
        common = CHOLMOD.getcommon(Ti)[]
        dbound = common.dbound
        common.dbound = M.opt.cholmod_dbound
        try
            CHOLMOD.factorize_p!(M.A, 0.0, M.inner)
        finally
            common.dbound = dbound
        end
    elseif M.opt.cholmod_algorithm == CHOLESKY
        CHOLMOD.cholesky!(M.inner, M.A; check = false)
    end
    return M
end

function solve_linear_system!(M::CHOLMODState{T, Ti}, rhs::Vector{T}) where {T, Ti}
    if issuccess(M.inner)
        perm, Bx = M.perm, M.Bx
        @inbounds for i in eachindex(perm)
            Bx[i] = rhs[perm[i]]
        end
        status = _cholmod_solve2(
            Ti, CHOLMOD.CHOLMOD_A, CHOLMOD.typedpointer(M.inner), pointer(M.B), C_NULL,
            M.X, C_NULL, M.Y, M.E, CHOLMOD.getcommon(Ti),
        )
        status == 1 || error("[CHOLMOD] cholmod_solve2 failed")
        x = Ptr{Float64}(unsafe_load(M.X[]).x)
        @inbounds for i in eachindex(perm)
            rhs[perm[i]] = unsafe_load(x, i)
        end
    end
    # If the factorization failed, we return the same
    # rhs to enter into a primal-dual regularization phase.
    return rhs
end

function MadCore.set_abs_floor!(M::CHOLMODState, v)
    old = M.opt.cholmod_abs_floor
    old == v && return old
    M.opt.cholmod_abs_floor = v
    M.invabsd_valid = false
    return old
end

# x = (L|D|Lᵀ)⁻¹ b with the factors of A(perm, perm): with `LDL`, solve with the unit lower
# triangle L, divide by |D|, then solve with Lᵀ. A Cholesky factor is already positive definite.
function solve_abs_linear_system!(M::CHOLMODState{T, Ti}, rhs::Vector{T}) where {T, Ti}
    M.opt.cholmod_algorithm == LDL || return solve_linear_system!(M, rhs)
    issuccess(M.inner) || return rhs
    perm, Bx = M.perm, M.Bx
    invabsd, pair, pl, pa12 = M.invabsd, M.pair, M.pl, M.pa12
    M.invabsd_valid || _set_abs_blocks!(M)
    @inbounds for i in eachindex(perm)
        Bx[i] = rhs[perm[i]]
    end
    common = CHOLMOD.getcommon(Ti)
    status = _cholmod_solve2(
        Ti, CHOLMOD.CHOLMOD_L, CHOLMOD.typedpointer(M.inner), pointer(M.B), C_NULL,
        M.X, C_NULL, M.Y, M.E, common,
    )
    status == 1 || error("[CHOLMOD] cholmod_solve2 failed")
    x = Ptr{Float64}(unsafe_load(M.X[]).x)
    n = length(perm)
    @inbounds for i in 1:n
        Bx[i] = unsafe_load(x, i)
    end
    # y = G L⁻¹ x, |B|⁻¹ y, then Gᵀ, with G = I + l e_j e_iᵀ for each block (i, j)
    @inbounds for i in 1:n
        j = pair[i]
        if j > 0
            y1 = Bx[i]
            y2 = Bx[j] + pl[i] * y1
            z1 = invabsd[i] * y1 + pa12[i] * y2
            z2 = pa12[i] * y1 + invabsd[j] * y2
            Bx[i] = z1 + pl[i] * z2
            Bx[j] = z2
        elseif j == 0
            Bx[i] *= invabsd[i]
        end
    end
    status = _cholmod_solve2(
        Ti, CHOLMOD.CHOLMOD_Lt, CHOLMOD.typedpointer(M.inner), pointer(M.B), C_NULL,
        M.X, C_NULL, M.Y, M.E, common,
    )
    status == 1 || error("[CHOLMOD] cholmod_solve2 failed")
    x = Ptr{Float64}(unsafe_load(M.X[]).x)
    @inbounds for i in eachindex(perm)
        rhs[perm[i]] = unsafe_load(x, i)
    end
    return rhs
end

# The unit lower part of the split solves: with `forward`, rhs ← G L⁻¹ P rhs (result in pivot
# order); otherwise rhs ← Pᵀ L⁻ᵀ Gᵀ rhs (rhs in pivot order). G = Π (I + l e_j e_iᵀ) over the blocks.
function solve_half_lower!(M::CHOLMODState{T, Ti}, rhs::Vector{T}, forward::Bool) where {T, Ti}
    M.opt.cholmod_algorithm == LDL || error("[CHOLMOD] the split solves need an LDLᵀ factorization")
    issuccess(M.inner) || return rhs
    M.invabsd_valid || _set_abs_blocks!(M)
    perm, Bx, pair, pl = M.perm, M.Bx, M.pair, M.pl
    n = length(perm)
    common = CHOLMOD.getcommon(Ti)
    if forward
        @inbounds for i in 1:n
            Bx[i] = rhs[perm[i]]
        end
        status = _cholmod_solve2(Ti, CHOLMOD.CHOLMOD_L, CHOLMOD.typedpointer(M.inner), pointer(M.B), C_NULL, M.X, C_NULL, M.Y, M.E, common)
        status == 1 || error("[CHOLMOD] cholmod_solve2 failed")
        x = Ptr{Float64}(unsafe_load(M.X[]).x)
        @inbounds for i in 1:n
            rhs[i] = unsafe_load(x, i)
        end
        @inbounds for i in 1:n                         # G: y_j += l y_i
            j = pair[i]
            j > 0 && (rhs[j] += pl[i] * rhs[i])
        end
    else
        @inbounds for i in 1:n                         # Gᵀ: z_i += l z_j
            j = pair[i]
            j > 0 && (rhs[i] += pl[i] * rhs[j])
        end
        copyto!(Bx, rhs)
        status = _cholmod_solve2(Ti, CHOLMOD.CHOLMOD_Lt, CHOLMOD.typedpointer(M.inner), pointer(M.B), C_NULL, M.X, C_NULL, M.Y, M.E, common)
        status == 1 || error("[CHOLMOD] cholmod_solve2 failed")
        x = Ptr{Float64}(unsafe_load(M.X[]).x)
        @inbounds for i in 1:n
            rhs[perm[i]] = unsafe_load(x, i)
        end
    end
    return rhs
end

# |B̃|^{-1/2} on the pivot-ordered v, leaving the pivots with skip[i] for the caller
function apply_half_abs_diag!(M::CHOLMODState, v::Vector, skip)
    M.invabsd_valid || _set_abs_blocks!(M)
    pair, hdiag, h12 = M.pair, M.hdiag, M.h12
    @inbounds for i in eachindex(pair)
        j = pair[i]
        if j > 0
            a, b = v[i], v[j]
            v[i] = hdiag[i] * a + h12[i] * b
            v[j] = h12[i] * a + hdiag[j] * b
        elseif j == 0 && !(skip !== nothing && skip[i])
            v[i] *= hdiag[i]
        end
    end
    return v
end

# What the merges across factors need: the pivot of each original row, the signed pivots, and
# which pivots are already in a block.
function abs_pivot_info(M::CHOLMODState)
    M.invabsd_valid || _set_abs_blocks!(M)
    return (; iperm = invperm(M.perm), d = _get_diagonal!(M.inner, similar(M.invabsd)), pair = M.pair)
end

# The split solves of M = L̂ L̂ᵀ, L̂ = Pᵀ L G⁻¹ |B̃|^{1/2}: with `forward`, rhs ← L̂⁻¹ rhs, the result in
# pivot order; otherwise rhs ← L̂⁻ᵀ rhs, rhs given in pivot order.
function solve_half_abs_linear_system!(M::CHOLMODState{T, Ti}, rhs::Vector{T}, forward::Bool) where {T, Ti}
    issuccess(M.inner) || return rhs
    if forward
        solve_half_lower!(M, rhs, true)
        apply_half_abs_diag!(M, rhs, nothing)
    else
        apply_half_abs_diag!(M, rhs, nothing)
        solve_half_lower!(M, rhs, false)
    end
    return rhs
end

const ABS_PAIR_TOL = 1.0e-8

# The blocks of |D| (see the fields of CHOLMODState). A 1×1 pivot dᵢ smaller than ABS_PAIR_TOL
# and the later pivot dⱼ of its largest multiplier l = L[j, i] form
# B = [dᵢ l dᵢ; l dᵢ l² dᵢ + dⱼ]: with L' = L (I - l e_j e_iᵀ), still unit lower triangular,
# L D Lᵀ = L' B̃ L'ᵀ exactly, B̃ the block diagonal with B on (i, j). |B| = V |Λ| Vᵀ, with |λ| at
# least the pivot bound so that a nearly singular block stays finite.
function _set_abs_blocks!(M::CHOLMODState{T, Ti}) where {T, Ti}
    n = length(M.perm)
    d = _get_diagonal!(M.inner, similar(M.invabsd))
    s = unsafe_load(CHOLMOD.typedpointer(M.inner))
    colp = unsafe_wrap(Array, Ptr{Ti}(s.p), n + 1, own = false)
    rows = unsafe_wrap(Array, Ptr{Ti}(s.i), s.nzmax, own = false)
    vals = unsafe_wrap(Array, Ptr{Float64}(s.x), s.nzmax, own = false)
    cnt = unsafe_wrap(Array, Ptr{Ti}(s.nz), n, own = false)
    floor = max(M.opt.cholmod_dbound, eps(Float64), M.opt.cholmod_abs_floor, M.opt.cholmod_abs_rel_floor * maximum(abs, d; init = 0.0))
    pair = M.pair
    fill!(pair, 0)
    for i in 1:n
        pair[i] == 0 || continue                       # already the second pivot of a block
        if abs(d[i]) < ABS_PAIR_TOL
            j, l = 0, 0.0
            for k in (colp[i] + 1):(colp[i] + cnt[i] - 1)    # 0-based; the diagonal is first
                r = Int(rows[k + 1]) + 1
                if pair[r] == 0 && abs(vals[k + 1]) > abs(l)
                    j, l = r, vals[k + 1]
                end
            end
            if j > 0
                d1, d2 = d[i], d[j]
                a, b, c = d1, l * d1, l * l * d1 + d2        # B = [a b; b c]
                m, r = (a + c) / 2, hypot((a - c) / 2, b)
                θ = atan(2b, a - c) / 2                       # eigenvector of m + r: (cos θ, sin θ)
                cθ, sθ = cos(θ), sin(θ)
                w1, w2 = inv(max(abs(m + r), floor)), inv(max(abs(m - r), floor))
                pair[i], pair[j] = j, -1
                M.pl[i] = l
                M.invabsd[i] = w1 * cθ^2 + w2 * sθ^2
                M.pa12[i] = (w1 - w2) * cθ * sθ
                M.invabsd[j] = w1 * sθ^2 + w2 * cθ^2
                h1, h2 = sqrt(w1), sqrt(w2)
                M.hdiag[i] = h1 * cθ^2 + h2 * sθ^2
                M.h12[i] = (h1 - h2) * cθ * sθ
                M.hdiag[j] = h1 * sθ^2 + h2 * cθ^2
                continue
            end
        end
        M.invabsd[i] = inv(max(abs(d[i]), floor))
        M.hdiag[i] = sqrt(M.invabsd[i])
    end
    M.invabsd_valid = true
    return M
end

# Copy the diagonal of D from CHOLMOD's simplicial LDL factor, where the diagonal is the
# first entry of each column.
function _get_diagonal!(F::CHOLMOD.Factor{T, Ti}, d::Vector{T}) where {T, Ti}
    s = unsafe_load(CHOLMOD.typedpointer(F))
    colptr = unsafe_wrap(Array, Ptr{Ti}(s.p), s.n + 1, own = false)
    nzvals = unsafe_wrap(Array, Ptr{T}(s.x), s.nzmax, own = false)
    for j in 1:s.n
        d[j] = nzvals[colptr[j] + 1]
    end
    return d
end

is_inertia(::CHOLMODState) = true
function _inertia_cholesky(M::CHOLMODState)
    n = size(M.tril, 1)
    if issuccess(M.inner)
        return (n, 0, 0)
    else
        return (0, n, 0)
    end
end
function _inertia_ldlt(M::CHOLMODState)
    n = size(M.tril, 1)
    if !issuccess(M.inner)
        return (0, n, 0)
    end
    D = M.d
    # Extract diagonal elements
    _get_diagonal!(M.inner, D)
    (pos, zero, neg) = (0, 0, 0)
    @inbounds for i in 1:n
        d = D[i]
        if d > 0
            pos += 1
        elseif d == 0
            zero += 1
        else
            neg += 1
        end
    end
    @assert pos + zero + neg == n
    return pos, zero, neg
end
function inertia(M::CHOLMODState)
    if M.opt.cholmod_algorithm == CHOLESKY
        return _inertia_cholesky(M)
    elseif M.opt.cholmod_algorithm == LDL
        return _inertia_ldlt(M)
    end
end
input_type(::Type{CHOLMODState}) = :csc
default_options(::Type{CHOLMODState}) = CHOLMODOptions()
MadCore.set_permutation!(opt::CHOLMODOptions, perm) = (opt.cholmod_user_perm = perm; opt)

improve!(M::CHOLMODState) = false
introduce(::CHOLMODState) = "cholmod v$(CHOLMOD.BUILD_VERSION)"
is_supported(::Type{CHOLMODState},::Type{Float32}) = true
is_supported(::Type{CHOLMODState},::Type{Float64}) = true
is_factorized(M::CHOLMODState) = issuccess(M.inner)

# CAMD with the primal rows in the first constraint set and the constraint rows in the second.
function MadCore.ordering_permutation(o::MadCore.PrimalFirstOrdering, A::SparseMatrixCSC)
    n = size(A, 1)
    o.n_primal >= 0 || throw(ArgumentError("PrimalFirstOrdering needs the number of primal rows"))
    Ap = Vector{Int64}(A.colptr) .- 1
    Ai = Vector{Int64}(A.rowval) .- 1
    P = Vector{Int64}(undef, n)
    C = Int64[i <= o.n_primal ? 0 : 1 for i in 1:n]
    status = ccall(
        (:camd_l_order, SparseArrays.LibSuiteSparse.libcamd), Int64,
        (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int64}),
        n, Ap, Ai, P, C_NULL, C_NULL, C,
    )
    status >= 0 || error("[CAMD] camd_l_order failed with status $status")
    return P .+ 1
end

# CAMD of the symmetric pattern with columns Ap/Ai (0-based), with the constraint sets C or none.
function _camd(n, Ap::Vector{Int64}, Ai::Vector{Int64}, C)
    P = Vector{Int64}(undef, n)
    status = ccall(
        (:camd_l_order, SparseArrays.LibSuiteSparse.libcamd), Int64,
        (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int64}),
        n, Ap, Ai, P, C_NULL, C_NULL, C === nothing ? C_NULL : C,
    )
    status >= 0 || error("[CAMD] camd_l_order failed with status $status")
    return P .+ 1
end

# A maximum matching of the constraint rows (> np) to the primal rows (<= np) they touch, by
# augmenting paths after a greedy start. mate[i] is the primal row of constraint row i, or 0.
function _match_constraints(A::SparseMatrixCSC, np)
    n = size(A, 1)
    adj = [Int[] for _ in 1:n]          # constraint row -> its primal rows
    for j in 1:np, k in A.colptr[j]:(A.colptr[j + 1] - 1)
        i = A.rowval[k]
        i > np && push!(adj[i], j)
    end
    mate = zeros(Int, n)                # both directions: primal j -> constraint, constraint i -> primal
    for i in (np + 1):n                 # greedy start
        for j in adj[i]
            if mate[j] == 0
                mate[j], mate[i] = i, j
                break
            end
        end
    end
    seen = zeros(Int, n)
    function augment(i, stamp)
        for j in adj[i]
            seen[j] == stamp && continue
            seen[j] = stamp
            if mate[j] == 0 || augment(mate[j], stamp)
                mate[j], mate[i] = i, j
                return true
            end
        end
        return false
    end
    for i in (np + 1):n
        mate[i] == 0 && !isempty(adj[i]) && augment(i, i)
    end
    return mate
end

function MadCore.ordering_permutation(o::MadCore.MatchedPairOrdering, A::SparseMatrixCSC)
    n, np = size(A, 1), o.n_primal
    np >= 0 || throw(ArgumentError("MatchedPairOrdering needs the number of primal rows"))
    mate = _match_constraints(A, np)
    # the compressed graph: a node per pair (primal, constraint) and per unmatched row
    node = zeros(Int, n)
    members = Vector{Tuple{Int, Int}}()
    for j in 1:n
        node[j] == 0 || continue
        if j <= np && mate[j] > 0
            push!(members, (j, mate[j])); node[j] = node[mate[j]] = length(members)
        elseif j > np && mate[j] > 0
            continue                    # numbered with its primal row
        else
            push!(members, (j, 0)); node[j] = length(members)
        end
    end
    for j in (np + 1):n                 # constraint rows matched to a primal row after them
        node[j] == 0 && (push!(members, (j, 0)); node[j] = length(members))
    end
    nc = length(members)
    I, J = Int[], Int[]
    for j in 1:n, k in A.colptr[j]:(A.colptr[j + 1] - 1)
        a, b = node[A.rowval[k]], node[j]
        a == b && continue
        push!(I, a, b); push!(J, b, a)
    end
    S = sparse(I, J, ones(length(I)), nc, nc)
    Pc = _camd(nc, Vector{Int64}(S.colptr) .- 1, Vector{Int64}(S.rowval) .- 1, nothing)
    perm = Int[]
    for c in Pc
        p, q = members[c]
        push!(perm, p); q > 0 && push!(perm, q)
    end
    return perm
end
