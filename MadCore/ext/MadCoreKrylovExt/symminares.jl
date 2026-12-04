# MinAres on the unreduced KKT system made symmetric by diagonal scalings (SymMinaresIterator).
#
# As in `aster/symgmres`, the bound-multiplier columns are scaled by |Z|^1/2 and their rows so
# that the system is symmetric. With the rows of `kktmul!` (lower: l_lower x - l_diag zₗ, upper:
# u_lower x + u_diag zᵤ) this gives
#
#     K̃ = R K C = [A  B; Bᵀ  E],
#
# with A the augmented block without the bound terms, B the scaled coupling of the bounds and E
# diagonal. Block elimination of the bound columns gives K̃ = L̂ diag(Kₐ, E) L̂ᵀ, where
# Kₐ = A - B E⁻¹ Bᵀ is the augmented matrix that is factorized as LDLᵀ, so
# M = L̂ diag(L|D|Lᵀ, |E|) L̂ᵀ is symmetric positive definite and M⁻¹ K̃ has eigenvalues ±1 when
# the factorization is exact. Bounds with a zero multiplier are solved directly and left out.

struct SymMinScaling{VT}
    c::VT     # column scaling C
    r::VT     # row scaling R
    el::VT    # E⁻¹ on the lower bounds (zero where the multiplier is zero)
    eu::VT    # E⁻¹ on the upper bounds
    ael::VT   # |E|⁻¹ on the lower bounds
    aeu::VT   # |E|⁻¹ on the upper bounds
    bl::VT    # entries of B for the lower bounds, -|zₗ|^1/2
    bu::VT    # entries of B for the upper bounds,  |zᵤ|^1/2
    hl::VT    # |E|^{-1/2} on the lower bounds, for the split solves
    hu::VT
end

# K̃ = R K C on full vectors
struct SymMinOperator{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}, S <: SymMinScaling}
    kkt::KKT
    u::KV
    v::KV
    s::S
end
Base.size(A::SymMinOperator) = (length(A.s.c), length(A.s.c))
Base.size(A::SymMinOperator, i::Integer) = size(A)[i]
Base.eltype(::SymMinOperator{T}) where {T} = T
function mul!(y::AbstractVector, A::SymMinOperator{T}, x::AbstractVector) where {T}
    full(A.u) .= A.s.c .* x
    mul!(A.v, A.kkt, A.u, one(T), zero(T))
    y .= A.s.r .* full(A.v)
    return y
end

# M⁻¹ = L̂⁻ᵀ diag((L|D|Lᵀ)⁻¹, |E|⁻¹) L̂⁻¹
struct SymMinPreconditioner{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}, S <: SymMinScaling}
    kkt::KKT
    u::KV
    s::S
end
function ldiv!(y::AbstractVector, P::SymMinPreconditioner, x::AbstractVector)
    u, s = P.u, P.s
    copyto!(full(u), x)
    zl, zu = dual_lb(u), dual_ub(u)
    # L̂⁻¹: x₁ - B E⁻¹ x₂
    u.xp_lr .-= s.bl .* s.el .* zl
    u.xp_ur .-= s.bu .* s.eu .* zu
    # diagonal: |E|⁻¹ x₂ and (L|D|Lᵀ)⁻¹ x₁
    zl .*= s.ael
    zu .*= s.aeu
    MadCore.solve_abs_linear_system!(P.kkt.linear_solver, primal_dual(u))
    # L̂⁻ᵀ: z₂ - E⁻¹ Bᵀ z₁
    zl .-= s.el .* s.bl .* u.xp_lr
    zu .-= s.eu .* s.bu .* u.xp_ur
    copyto!(y, full(u))
    return y
end

struct SymMinaresState{T, KKT <: AbstractKKTSystem{T}, VT, Op, Prec, W} <: AbstractIterator{T}
    method::Symbol      # :minares or :minres
    kkt::KKT
    s::SymMinScaling{VT}
    rhs::VT
    op::Op
    prec::Prec
    workspace::W
    opt::KrylovOptions{T}
    cnt::MadNLPCounters
    logger::MadNLPLogger
end

function SymMinaresState(
        kkt::AbstractKKTSystem{T};
        opt = default_options(KrylovState, sqrt(eps(T))),
        logger = MadNLPLogger(),
        cnt = MadNLPCounters(),
        method::Symbol = :minares,
    ) where {T}
    u = UnreducedKKTVector(kkt)
    VT = typeof(full(u))
    n = length(full(u))
    nlb, nub = length(kkt.l_lower), length(kkt.u_lower)
    s = SymMinScaling(similar(full(u)), similar(full(u)), (VT(undef, k) for k in (nlb, nub, nlb, nub, nlb, nub, nlb, nub))...)
    op = SymMinOperator(kkt, u, UnreducedKKTVector(kkt), s)
    prec = SymMinPreconditioner(kkt, UnreducedKKTVector(kkt), s)
    if method in (:split_minres, :split_minares, :split_minares_ar)
        op = SymSplitOperator(op, kkt, s, UnreducedKKTVector(kkt), VT(undef, n), VT(undef, n), VT(undef, n))
    elseif method in (:lsqr, :lsmr, :cgls)
        op = SymKNOperator(op, SymSignedPreconditioner(kkt, UnreducedKKTVector(kkt), s), VT(undef, n))
    end
    workspace = method in (:minres, :split_minres) ? Krylov.MinresWorkspace(n, n, VT) :
        method === :lsqr ? Krylov.LsqrWorkspace(n, n, VT) : method === :lsmr ? Krylov.LsmrWorkspace(n, n, VT) :
        method === :cgls ? Krylov.CglsWorkspace(n, n, VT) :
        method === :gmres ? Krylov.GmresWorkspace(n, n, VT; memory = opt.krylov_memory) : Krylov.MinaresWorkspace(n, n, VT)
    return SymMinaresState(method, kkt, s, similar(full(u)), op, prec, workspace, convert(KrylovOptions{T}, opt), cnt, logger)
end

_inv_or_zero(a) = ifelse(iszero(a), zero(a), inv(a))

function set_scaling!(it::SymMinaresState{T}) where {T}
    kkt, s = it.kkt, it.s
    np = length(kkt.pr_diag) + length(kkt.du_diag)
    nlb = length(kkt.l_lower)
    il = (np + 1):(np + nlb)
    iu = (np + nlb + 1):length(s.c)
    fill!(view(s.c, 1:np), one(T))
    fill!(view(s.r, 1:np), one(T))
    # symmetry of the coupling: lower r l_lower = -c, upper r u_lower = c
    view(s.c, il) .= sqrt.(abs.(kkt.l_lower))
    view(s.c, iu) .= sqrt.(abs.(kkt.u_lower))
    view(s.r, il) .= .-view(s.c, il) .* _inv_or_zero.(kkt.l_lower)
    view(s.r, iu) .= view(s.c, iu) .* _inv_or_zero.(kkt.u_lower)
    s.bl .= .-view(s.c, il)
    s.bu .= view(s.c, iu)
    # E = r (-l_diag) c on the lower bounds and r u_diag c on the upper ones
    s.el .= _inv_or_zero.(sign.(kkt.l_lower) .* kkt.l_diag)
    s.eu .= _inv_or_zero.(sign.(kkt.u_lower) .* kkt.u_diag)
    s.ael .= abs.(s.el)
    s.aeu .= abs.(s.eu)
    s.hl .= sqrt.(s.ael)
    s.hu .= sqrt.(s.aeu)
    return
end

# Cycles of at most `krylov_max_iter` MinAres steps, each from the true residual of the solution so far.
function solve_refine!(x::VT, it::SymMinaresState{T}, b::VT, w::VT; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    kkt = it.kkt
    norm_b = norm(full(b), Inf)
    fill!(full(x), zero(T))
    it.cnt.ir = 0
    norm_b == zero(T) && return true
    set_scaling!(it)
    it.op isa SymSplitOperator && set_cross!(it.op.cross, kkt, it.s)

    # the bounds with zero multipliers: -l_diag dzₗ = bₗ, u_diag dzᵤ = bᵤ
    dual_lb(x) .= ifelse.(iszero.(kkt.l_lower), .-dual_lb(b) ./ kkt.l_diag, zero(T))
    dual_ub(x) .= ifelse.(iszero.(kkt.u_lower), dual_ub(b) ./ kkt.u_diag, zero(T))
    copyto!(full(w), full(b))
    mul!(w, kkt, x, -one(T), one(T))

    residual_ratio = T(Inf)
    for _ in 1:it.opt.krylov_max_cycles
        it.rhs .= it.s.r .* full(w)
        itmax = max_iter_factor * it.opt.krylov_max_iter
        if it.op isa SymSplitOperator
            _sym_split_solve!(it.method, it.workspace, it.op, it.rhs, T(it.opt.krylov_tol), itmax)
            full(x) .+= it.s.c .* it.rhs
        elseif it.op isa SymKNOperator
            _sym_kn_solve!(it.method, it.workspace, it.op, it.rhs, T(it.opt.krylov_tol), itmax)
            full(x) .+= it.s.c .* it.rhs
        else
            _symsolve!(it.method, it.workspace, it.op, it.rhs, it.prec, T(it.opt.krylov_tol), itmax)
            full(x) .+= it.s.c .* Krylov.solution(it.workspace)
        end
        it.cnt.ir += Krylov.iteration_count(it.workspace)

        copyto!(full(w), full(b))
        mul!(w, kkt, x, -one(T), one(T))
        residual_ratio = norm(full(w), Inf) / (min(norm(full(x), Inf), T(1.0e6) * norm_b) + norm_b)
        (residual_ratio < it.opt.krylov_tol || !isfinite(residual_ratio)) && break
    end
    @debug(
        it.logger,
        @sprintf(
            "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
            it.cnt.ir, residual_ratio,
        ),
    )
    return residual_ratio < it.opt.krylov_acceptable_tol
end

# The 2×2 blocks that merge the pivot E of a bound row with the pivot q of its variable in the
# factorization of the augmented system (see set_cross!): per lower/upper bound, q (0 for none),
# the multiplier l and the entries (h11, h12, h22) of |B|^{-1/2}; skip marks the merged pivots q.
struct CrossBlocks{VT, VI}
    ql::VI; ll::VT; al::VT; bl::VT; cl::VT
    qu::VI; lu::VT; au::VT; bu::VT; cu::VT
    skip::Vector{Bool}
end
CrossBlocks(VT, nlb, nub, n) = CrossBlocks(zeros(Int, nlb), VT(undef, nlb), VT(undef, nlb), VT(undef, nlb), VT(undef, nlb),
    zeros(Int, nub), VT(undef, nub), VT(undef, nub), VT(undef, nub), VT(undef, nub), zeros(Bool, n))

const CROSS_COUPLING = 0.1   # merge when l² |E| ≥ CROSS_COUPLING |d_q|
const CROSS_FLOOR = 1.0e-10

# |B|^{-1/2} entries of B = [d1 l d1; l d1 l² d1 + d2]
function _half_block(d1, d2, l)
    a, b, c = d1, l * d1, l * l * d1 + d2
    m, r = (a + c) / 2, hypot((a - c) / 2, b)
    θ = atan(2b, a - c) / 2
    cθ, sθ = cos(θ), sin(θ)
    h1, h2 = inv(sqrt(max(abs(m + r), CROSS_FLOOR))), inv(sqrt(max(abs(m - r), CROSS_FLOOR)))
    return h1 * cθ^2 + h2 * sθ^2, (h1 - h2) * cθ * sθ, h1 * sθ^2 + h2 * cθ^2
end

# For each bound k on variable i with nonzero multiplier, its pivot E = 1/el in K̃'s elimination and
# the pivot d_q of row i in the factorization: in the coordinates y of the split solves the bound
# couples into pivot q with l = B E⁻¹ w_i (the unit lower factor leaves pivot q unchanged), and the
# pair is one 2×2 block when strongly coupled. A pivot already in a block of the factorization, or
# taken by the other bound of the same variable, is left alone.
function set_cross!(X::CrossBlocks, kkt, s)
    info = MadCore.abs_pivot_info(kkt.linear_solver)
    iperm, d, pair, w = info.iperm, info.d, info.pair, info.w
    fill!(X.skip, false)
    best = Dict{Int, Float64}()
    for (ind, q_, l_, a_, b_, c_, bb, ee) in ((kkt.ind_lb, X.ql, X.ll, X.al, X.bl, X.cl, s.bl, s.el), (kkt.ind_ub, X.qu, X.lu, X.au, X.bu, X.cu, s.bu, s.eu))
        fill!(q_, 0)
        for k in eachindex(ind)
            iszero(ee[k]) && continue
            i = ind[k]; q = iperm[i]
            pair[q] == 0 || continue
            E = inv(ee[k]); l = bb[k] * ee[k] * w[i]
            ρ = l^2 * abs(E) / max(abs(d[q]), eps())
            (ρ >= CROSS_COUPLING && ρ > get(best, q, 0.0)) || continue
            best[q] = ρ
            q_[k], l_[k] = q, l
            a_[k], b_[k], c_[k] = _half_block(E, d[q], l)
        end
    end
    # a pivot claimed by both bounds of a variable keeps the more strongly coupled one
    for (q_, ll, ee) in ((X.ql, X.ll, s.el), (X.qu, X.lu, s.eu)), k in eachindex(q_)
        q = q_[k]; q == 0 && continue
        abs(ll[k]^2 * abs(inv(ee[k])) / max(abs(d[q]), eps()) - best[q]) <= 1e-12 * best[q] || (q_[k] = 0; continue)
        X.skip[q] && (q_[k] = 0; continue)
        X.skip[q] = true
    end
    return X
end

# Split solves of M = L̂ L̂ᵀ for K̃: L̂ = L̂₀ Γ⁻¹ |B̃|^{1/2}, L̂₀ the elimination of the bound columns
# followed by the unit lower factor of the augmented system, Γ the cross couplings. forward:
# v ← L̂⁻¹ v, backward: v ← L̂⁻ᵀ v (the augmented part in the solver's pivot order).
function _sym_half!(kkt, s, X, u, v, forward::Bool)
    copyto!(full(u), v)
    zl, zu = dual_lb(u), dual_ub(u)
    pd = primal_dual(u)
    ls = kkt.linear_solver
    if forward
        u.xp_lr .-= s.bl .* s.el .* zl
        u.xp_ur .-= s.bu .* s.eu .* zu
        MadCore.solve_half_lower!(ls, pd, true)
        for (q_, l_, z) in ((X.ql, X.ll, zl), (X.qu, X.lu, zu)), k in eachindex(q_)
            q_[k] > 0 && (pd[q_[k]] += l_[k] * z[k])
        end
        MadCore.apply_half_abs_diag!(ls, pd, X.skip)
        _cross_diag!(X, s, zl, zu, pd)
    else
        _cross_diag!(X, s, zl, zu, pd)
        MadCore.apply_half_abs_diag!(ls, pd, X.skip)
        for (q_, l_, z) in ((X.ql, X.ll, zl), (X.qu, X.lu, zu)), k in eachindex(q_)
            q_[k] > 0 && (z[k] += l_[k] * pd[q_[k]])
        end
        MadCore.solve_half_lower!(ls, pd, false)
        zl .-= s.el .* s.bl .* u.xp_lr
        zu .-= s.eu .* s.bu .* u.xp_ur
    end
    copyto!(v, full(u))
    return v
end

# |B|^{-1/2} on the merged pairs (bound k, pivot q), |E|^{-1/2} on the other bounds
function _cross_diag!(X, s, zl, zu, pd)
    for (q_, a_, b_, c_, z, h) in ((X.ql, X.al, X.bl, X.cl, zl, s.hl), (X.qu, X.au, X.bu, X.cu, zu, s.hu)), k in eachindex(q_)
        q = q_[k]
        if q > 0
            y1, y2 = z[k], pd[q]
            z[k] = a_[k] * y1 + b_[k] * y2
            pd[q] = b_[k] * y1 + c_[k] * y2
        else
            z[k] *= h[k]
        end
    end
    return nothing
end

# C = L̂⁻¹ K̃ L̂⁻ᵀ
struct SymSplitOperator{T, Op, KKT, S, X, KV, VT}
    A::Op          # K̃
    kkt::KKT
    s::S
    cross::X
    u::KV
    t1::VT
    t2::VT
    bhat::VT
end
function SymSplitOperator(A::SymMinOperator{T}, kkt, s, u, t1, t2, bhat) where {T}
    X = CrossBlocks(typeof(t1), length(kkt.l_lower), length(kkt.u_lower), length(primal_dual(u)))
    return SymSplitOperator{T, typeof(A), typeof(kkt), typeof(s), typeof(X), typeof(u), typeof(t1)}(A, kkt, s, X, u, t1, t2, bhat)
end
Base.size(C::SymSplitOperator) = size(C.A)
Base.size(C::SymSplitOperator, i::Integer) = size(C.A, i)
Base.eltype(::SymSplitOperator{T}) where {T} = T
_half!(C::SymSplitOperator, v, forward) = _sym_half!(C.kkt, C.s, C.cross, C.u, v, forward)
function mul!(y::AbstractVector, C::SymSplitOperator, v::AbstractVector)
    copyto!(C.t1, v)
    _half!(C, C.t1, false)
    mul!(C.t2, C.A, C.t1)
    _half!(C, C.t2, true)
    return copyto!(y, C.t2)
end

# Stops on the residual of K̃ x = b (method :split_minares_ar: on ‖K̃ r‖ relative to ‖K̃‖∞), x = L̂⁻ᵀ ŷ.
struct SymSplitStop{T, Op, VT}
    C::Op
    b::VT
    x::VT
    r::VT
    q::VT
    aresidual::Bool
    normK::T
    tol::T
end
function (c::SymSplitStop{T})(ws) where {T}
    C = c.C
    copyto!(c.x, ws.x)
    _half!(C, c.x, false)
    mul!(c.r, C.A, c.x)
    c.r .= c.b .- c.r
    nb = norm(c.b, Inf)
    denom = min(norm(c.x, Inf), T(1.0e6) * nb) + nb
    c.aresidual || return norm(c.r, Inf) <= c.tol * denom
    mul!(c.q, C.A, c.r)
    return norm(c.q, Inf) <= c.tol * c.normK * denom
end

# ‖K̃‖∞ bounded by the row sums of |K̃|: those of the augmented matrix plus the bound coupling B
# and the bound diagonal E
function _sym_norm_inf(C::SymSplitOperator{T}) where {T}
    kkt, s = C.kkt, C.s
    A = kkt.aug_com
    rs = zeros(T, size(A, 1))
    rows, vals = rowvals(A), nonzeros(A)
    for j in 1:size(A, 2), k in nzrange(A, j)
        i, a = rows[k], abs(vals[k])
        rs[i] += a
        i == j || (rs[j] += a)
    end
    # the bound terms: Σ on the diagonal of A is replaced in K̃ by the coupling B and E
    view(rs, kkt.ind_lb) .+= abs.(s.bl)
    view(rs, kkt.ind_ub) .+= abs.(s.bu)
    m = maximum(rs; init = zero(T))
    m = max(m, maximum(abs.(s.bl) .+ abs.(_inv_or_zero.(s.el)); init = zero(T)))
    return max(m, maximum(abs.(s.bu) .+ abs.(_inv_or_zero.(s.eu)); init = zero(T)))
end

# Plain MINRES/MinAres on C; the solution x = L̂⁻ᵀ ŷ overwrites b.
function _sym_split_solve!(method, ws, C::SymSplitOperator, b, rtol::T, itmax) where {T}
    bhat = copyto!(C.bhat, b)
    _half!(C, bhat, true)
    ar = method === :split_minares_ar
    stop = SymSplitStop(C, b, similar(b), similar(b), similar(b), ar, ar ? T(_sym_norm_inf(C)) : one(T), rtol)
    if method === :split_minres
        Krylov.minres!(ws, C, bhat; atol = zero(T), rtol = zero(T), etol = zero(T), conlim = T(Inf), itmax, callback = stop)
    else
        Krylov.minares!(ws, C, bhat; atol = zero(T), rtol = zero(T), Artol = zero(T), itmax, callback = stop)
    end
    copyto!(b, Krylov.solution(ws))
    return _half!(C, b, false)
end

# N = C⁻¹ P⁻¹ R⁻¹, P the factorized unreduced system (solve_kkt!): the signed preconditioner of
# GMRES, symmetric for K̃.
struct SymSignedPreconditioner{KKT, KV, S}
    kkt::KKT
    u::KV
    s::S
end
function ldiv!(y::AbstractVector, P::SymSignedPreconditioner, x::AbstractVector)
    full(P.u) .= _inv_or_zero.(P.s.r) .* x
    solve_kkt!(P.kkt, P.u)
    y .= _inv_or_zero.(P.s.c) .* full(P.u)
    return y
end

# K̃ N, with (K̃ N)ᵀ = N K̃
struct SymKNOperator{T, Op, P, VT}
    A::Op
    N::P
    t::VT
end
SymKNOperator(A::SymMinOperator{T}, N, t) where {T} = SymKNOperator{T, typeof(A), typeof(N), typeof(t)}(A, N, t)
Base.size(C::SymKNOperator) = size(C.A)
Base.size(C::SymKNOperator, i::Integer) = size(C.A, i)
Base.eltype(::SymKNOperator{T}) where {T} = T
mul!(y::AbstractVector, C::SymKNOperator, z::AbstractVector) = (ldiv!(C.t, C.N, z); mul!(y, C.A, C.t))
function mul!(y::AbstractVector, Ca::Adjoint{<:Any, <:SymKNOperator}, v::AbstractVector)
    C = parent(Ca)
    mul!(C.t, C.A, v)
    return ldiv!(y, C.N, C.t)
end
Base.adjoint(C::SymKNOperator) = Adjoint(C)

# LSQR/LSMR/CGLS on K̃ N; x = N z overwrites b.
function _sym_kn_solve!(method, ws, C::SymKNOperator, b, rtol::T, itmax) where {T}
    if method === :cgls
        nb = norm(b)
        Krylov.cgls!(ws, C, b; atol = zero(T), rtol = zero(T), itmax, callback = w -> norm(w.r) <= rtol * nb)
    else
        kw = (; atol = zero(T), rtol = zero(T), btol = rtol, axtol = zero(T), etol = zero(T), conlim = T(Inf), itmax)
        method === :lsqr ? Krylov.lsqr!(ws, C, b; kw...) : Krylov.lsmr!(ws, C, b; kw...)
    end
    return ldiv!(b, C.N, copy(Krylov.solution(ws)))
end
