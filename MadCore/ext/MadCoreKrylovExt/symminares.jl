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
    s = SymMinScaling(similar(full(u)), similar(full(u)), (VT(undef, k) for k in (nlb, nub, nlb, nub, nlb, nub))...)
    op = SymMinOperator(kkt, u, UnreducedKKTVector(kkt), s)
    prec = SymMinPreconditioner(kkt, UnreducedKKTVector(kkt), s)
    workspace = method === :minres ? Krylov.MinresWorkspace(n, n, VT) :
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

    # the bounds with zero multipliers: -l_diag dzₗ = bₗ, u_diag dzᵤ = bᵤ
    dual_lb(x) .= ifelse.(iszero.(kkt.l_lower), .-dual_lb(b) ./ kkt.l_diag, zero(T))
    dual_ub(x) .= ifelse.(iszero.(kkt.u_lower), dual_ub(b) ./ kkt.u_diag, zero(T))
    copyto!(full(w), full(b))
    mul!(w, kkt, x, -one(T), one(T))

    residual_ratio = T(Inf)
    for _ in 1:it.opt.krylov_max_cycles
        it.rhs .= it.s.r .* full(w)
        _symsolve!(it.method, it.workspace, it.op, it.rhs, it.prec, T(it.opt.krylov_tol), max_iter_factor * it.opt.krylov_max_iter)
        full(x) .+= it.s.c .* Krylov.solution(it.workspace)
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
