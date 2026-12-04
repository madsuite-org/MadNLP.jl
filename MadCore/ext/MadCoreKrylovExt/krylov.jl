# The tolerances have the type `T` of the solver (any `Real`, e.g. a `ForwardDiff.Dual`).
@kwdef mutable struct KrylovOptions{T <: Real} <: AbstractOptions
    krylov_memory::Int = 20
    krylov_max_iter::Int = 10
    krylov_max_cycles::Int = 5
    krylov_tol::T
    krylov_acceptable_tol::T
end

Base.convert(::Type{KrylovOptions{T}}, opt::KrylovOptions) where {T} = KrylovOptions{T}(
    opt.krylov_memory, opt.krylov_max_iter, opt.krylov_max_cycles, opt.krylov_tol, opt.krylov_acceptable_tol,
)

# The KKT system acting on the full vector of an `UnreducedKKTVector`.
struct KKTOperator{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}}
    kkt::KKT
    x::KV
    y::KV
end
Base.size(A::KKTOperator) = (length(full(A.x)), length(full(A.x)))
Base.size(A::KKTOperator, i::Integer) = size(A)[i]
Base.eltype(::KKTOperator{T}) where {T} = T
function mul!(y::AbstractVector, A::KKTOperator{T}, x::AbstractVector) where {T}
    copyto!(full(A.x), x)
    mul!(A.y, A.kkt, A.x, one(T), zero(T))
    copyto!(y, full(A.y))
    return y
end

# The factorized KKT system, used as a right preconditioner.
struct KKTPreconditioner{T, KKT <: AbstractKKTSystem{T}, KV <: AbstractKKTVector{T}}
    kkt::KKT
    x::KV
end
function ldiv!(y::AbstractVector, P::KKTPreconditioner, x::AbstractVector)
    copyto!(full(P.x), x)
    solve_kkt!(P.kkt, P.x)
    copyto!(y, full(P.x))
    return y
end

struct KrylovState{T, KKT <: AbstractKKTSystem{T}, Op, Prec, W} <: AbstractIterator{T}
    kkt::KKT
    op::Op
    prec::Prec
    workspace::W
    opt::KrylovOptions{T}
    cnt::MadNLPCounters
    logger::MadNLPLogger
end

function KrylovState(
    kkt::AbstractKKTSystem{T};
    opt = default_options(KrylovState, sqrt(eps(T))),
    logger = MadNLPLogger(),
    cnt = MadNLPCounters(),
) where {T}
    op = KKTOperator(kkt, UnreducedKKTVector(kkt), UnreducedKKTVector(kkt))
    prec = KKTPreconditioner(kkt, UnreducedKKTVector(kkt))
    n = length(full(op.x))
    workspace = Krylov.GmresWorkspace(n, n, typeof(full(op.x)); memory = opt.krylov_memory)
    return KrylovState(kkt, op, prec, workspace, convert(KrylovOptions{T}, opt), cnt, logger)
end

default_options(::Type{KrylovState}, tol) =
    KrylovOptions(krylov_tol = tol^(5 / 4), krylov_acceptable_tol = tol^(5 / 8))

# GMRES cycles of at most `krylov_max_iter` steps, each on the true residual of the solution so
# far: GMRES's own residual estimate can fall far below the true residual when the
# factorization is inexact (a shifted or statically pivoted LDLᵀ), and only a restart from the
# true residual corrects the solution beyond that point.
function solve_refine!(x::VT, it::KrylovState{T}, b::VT, w::VT; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    norm_b = norm(full(b), Inf)
    fill!(full(x), zero(T))
    norm_b == zero(T) && return true

    copyto!(full(w), full(b))
    it.cnt.ir = 0
    residual_ratio = T(Inf)
    for _ in 1:it.opt.krylov_max_cycles
        Krylov.gmres!(
            it.workspace, it.op, full(w);
            N = it.prec, ldiv = true,
            atol = zero(T), rtol = T(it.opt.krylov_tol),
            itmax = max_iter_factor * it.opt.krylov_max_iter,
        )
        full(x) .+= Krylov.solution(it.workspace)
        it.cnt.ir += Krylov.iteration_count(it.workspace)

        # Residual ratio of the refined solution, as in RichardsonIterator.
        copyto!(full(w), full(b))
        mul!(w, it.kkt, x, -one(T), one(T))
        residual_ratio = norm(full(w), Inf) / (min(norm(full(x), Inf), 1.0e6 * norm_b) + norm_b)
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

# MinAres refinement on the augmented (reduced) system, which is symmetric, preconditioned by the
# positive definite L|D|Lᵀ built from the factors of the shifted factorization.

# The augmented matrix the linear solver factorizes, before its scaling and shifts.
struct AugmentedOperator{T, MT}
    A::MT
    n::Int
end
AugmentedOperator(kkt::AbstractKKTSystem{T}) where {T} =
    AugmentedOperator{T, typeof(kkt.aug_com)}(kkt.aug_com, size(kkt.aug_com, 1))
Base.size(A::AugmentedOperator) = (A.n, A.n)
Base.size(A::AugmentedOperator, i::Integer) = size(A)[i]
Base.eltype(::AugmentedOperator{T}) where {T} = T
mul!(y::AbstractVector, A::AugmentedOperator, x::AbstractVector) = mul!(y, Symmetric(A.A, :L), x)

# (L|D|Lᵀ)⁻¹, symmetric positive definite.
struct AbsLDLPreconditioner{LS}
    linear_solver::LS
end
function ldiv!(y::AbstractVector, P::AbsLDLPreconditioner, x::AbstractVector)
    copyto!(y, x)
    MadCore.solve_abs_linear_system!(P.linear_solver, y)
    return y
end

# `method` is `:minares` or `:minres`; both run on the same operator and preconditioner.
struct MinaresState{T, KKT <: AbstractKKTSystem{T}, Op, Prec, W, VT} <: AbstractIterator{T}
    method::Symbol
    kkt::KKT
    op::Op
    prec::Prec
    workspace::W
    rhs::VT
    opt::KrylovOptions{T}
    cnt::MadNLPCounters
    logger::MadNLPLogger
end

function MinaresState(
    kkt::AbstractKKTSystem{T};
    opt = default_options(MinaresState, sqrt(eps(T))),
    logger = MadNLPLogger(),
    cnt = MadNLPCounters(),
    method::Symbol = :minares,
) where {T}
    op = AugmentedOperator(kkt)
    prec = AbsLDLPreconditioner(kkt.linear_solver)
    VT = typeof(kkt.pr_diag)
    n = op.n
    if method in (:split_minres, :split_minares, :split_minares_ar)
        op = SplitOperator{T, typeof(op), typeof(kkt.linear_solver), VT}(op, kkt.linear_solver, VT(undef, n), VT(undef, n), VT(undef, n))
    end
    if method in (:lsqr, :lsmr, :cgls)
        op = KNOperator{T, typeof(op), typeof(kkt.linear_solver), VT}(op, kkt.linear_solver, VT(undef, n))
    end
    workspace = method === :lsqr ? Krylov.LsqrWorkspace(n, n, VT) : method === :cgls ? Krylov.CglsWorkspace(n, n, VT) : method === :lsmr ? Krylov.LsmrWorkspace(n, n, VT) :
        method in (:minres, :split_minres) ? Krylov.MinresWorkspace(n, n, VT) :
        method === :gmres ? Krylov.GmresWorkspace(n, n, VT; memory = opt.krylov_memory) : Krylov.MinaresWorkspace(n, n, VT)
    return MinaresState(method, kkt, op, prec, workspace, VT(undef, n), convert(KrylovOptions{T}, opt), cnt, logger)
end

default_options(::Type{MinaresState}, tol) = default_options(KrylovState, tol)

# Each cycle eliminates the bound multipliers from the true residual of the unreduced system,
# solves the augmented system by MinAres, and recovers the bound multipliers, as `solve_kkt!`
# does with a direct solve.
function solve_refine!(x::VT, it::MinaresState{T}, b::VT, w::VT; max_iter_factor::Integer = 1) where {T, VT <: AbstractKKTVector{T}}
    @debug(it.logger, "Iterative solver initiated")
    norm_b = norm(full(b), Inf)
    fill!(full(x), zero(T))
    norm_b == zero(T) && return true

    copyto!(full(w), full(b))
    it.cnt.ir = 0
    residual_ratio = T(Inf)
    aresidual = it.method === :split_minares_ar
    normK = aresidual ? _symnorm_inf(it.kkt.aug_com) : one(T)
    for _ in 1:it.opt.krylov_max_cycles
        reduce_rhs!(it.kkt, w)
        copyto!(it.rhs, primal_dual(w))
        itmax = max_iter_factor * it.opt.krylov_max_iter
        if it.op isa KNOperator
            _kn_solve!(it.method, it.workspace, it.op, it.rhs, T(it.opt.krylov_tol), itmax)
            copyto!(primal_dual(w), it.rhs)
        elseif it.op isa SplitOperator
            _split_solve!(it.method === :split_minres ? :minres : it.method, it.workspace, it.op, it.rhs, it.op.bhat, T(it.opt.krylov_tol), itmax, normK)
            copyto!(primal_dual(w), it.rhs)
        else
            _symsolve!(it.method, it.workspace, it.op, it.rhs, it.prec, T(it.opt.krylov_tol), itmax)
            copyto!(primal_dual(w), Krylov.solution(it.workspace))
        end
        finish_aug_solve!(it.kkt, w)
        full(x) .+= full(w)
        it.cnt.ir += Krylov.iteration_count(it.workspace)

        copyto!(full(w), full(b))
        mul!(w, it.kkt, x, -one(T), one(T))
        denom = min(norm(full(x), Inf), 1.0e6 * norm_b) + norm_b
        residual_ratio = aresidual ? _aresidual(it, w) / (normK * denom) : norm(full(w), Inf) / denom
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

# ‖K‖∞ of the symmetric matrix whose lower triangle is A
function _symnorm_inf(A)
    s = zeros(eltype(nonzeros(A)), size(A, 1))
    rows, vals = rowvals(A), nonzeros(A)
    for j in 1:size(A, 2), k in nzrange(A, j)
        i, a = rows[k], abs(vals[k])
        s[i] += a
        i == j || (s[j] += a)
    end
    return maximum(s; init = zero(eltype(s)))
end

# ‖K r‖∞ of the augmented residual r that the unreduced residual w reduces to (as reduce_rhs!)
function _aresidual(it::MinaresState, w)
    kkt = it.kkt
    r = copy(primal_dual(w))
    view(r, kkt.ind_lb) .-= dual_lb(w) ./ kkt.l_diag
    view(r, kkt.ind_ub) .-= dual_ub(w) ./ kkt.u_diag
    q = similar(r)
    mul!(q, it.op isa SplitOperator ? it.op.A : it.op, r)
    return norm(q, Inf)
end

# Stops MINRES/MinAres on the true residual of the system they solve, ‖b - A x‖∞ relative to
# ‖x‖∞ + ‖b‖∞ as the refinement measures it, in place of their own tests in the M⁻¹-norm.
struct TrueResidualStop{T, Op, VT}
    A::Op
    b::VT
    r::VT
    tol::T
end
function (c::TrueResidualStop{T})(ws) where {T}
    x = ws.x
    mul!(c.r, c.A, x)
    c.r .= c.b .- c.r
    nb = norm(c.b, Inf)
    return norm(c.r, Inf) <= c.tol * (min(norm(x, Inf), T(1.0e6) * nb) + nb)
end

# `:gmres` (for comparison) uses the same SPD preconditioner, applied on the right. MINRES and
# MinAres run with their own tests off, stopped by `TrueResidualStop` or `itmax`.
function _symsolve!(method, ws, A, b, M, rtol::T, itmax) where {T}
    method === :gmres && return Krylov.gmres!(ws, A, b; N = M, ldiv = true, atol = zero(T), rtol, itmax)
    stop = TrueResidualStop(A, b, similar(b), rtol)
    method === :minres && return Krylov.minres!(ws, A, b; M, ldiv = true, atol = zero(T), rtol = zero(T), etol = zero(T), itmax, callback = stop)
    return Krylov.minares!(ws, A, b; M, ldiv = true, atol = zero(T), rtol = zero(T), Artol = zero(T), itmax, callback = stop)
end

# Split preconditioning: plain MinAres/MINRES on C = L̂⁻¹ K L̂⁻ᵀ, M = L̂ L̂ᵀ = L|B̃|Lᵀ, so that no
# M⁻¹ inner product (cond(M) can reach 1e24) is formed.
struct SplitOperator{T, Op, LS, VT}
    A::Op
    ls::LS
    t1::VT
    t2::VT
    bhat::VT    # the right-hand side L̂⁻¹ b of the split system
end
Base.size(C::SplitOperator) = size(C.A)
Base.size(C::SplitOperator, i::Integer) = size(C.A, i)
Base.eltype(::SplitOperator{T}) where {T} = T
function mul!(y::AbstractVector, C::SplitOperator, v::AbstractVector)
    copyto!(C.t1, v)
    MadCore.solve_half_abs_linear_system!(C.ls, C.t1, false)
    mul!(C.t2, C.A, C.t1)
    MadCore.solve_half_abs_linear_system!(C.ls, C.t2, true)
    copyto!(y, C.t2)
    return y
end

# The true residual of x = L̂⁻ᵀ ŷ for K x = b, as in TrueResidualStop.
struct SplitTrueResidualStop{T, Op, LS, VT}
    A::Op
    ls::LS
    b::VT
    x::VT
    r::VT
    tol::T
end
function (c::SplitTrueResidualStop{T})(ws) where {T}
    copyto!(c.x, ws.x)
    MadCore.solve_half_abs_linear_system!(c.ls, c.x, false)
    mul!(c.r, c.A, c.x)
    c.r .= c.b .- c.r
    nb = norm(c.b, Inf)
    return norm(c.r, Inf) <= c.tol * (min(norm(c.x, Inf), T(1.0e6) * nb) + nb)
end

# The A-residual ‖K r‖∞ of x = L̂⁻ᵀ ŷ, relative to ‖K‖∞ (‖x‖∞ + ‖b‖∞): MinAres's own quantity.
struct SplitAResidualStop{T, Op, LS, VT}
    A::Op
    ls::LS
    b::VT
    x::VT
    r::VT
    q::VT
    normK::T
    tol::T
end
function (c::SplitAResidualStop{T})(ws) where {T}
    copyto!(c.x, ws.x)
    MadCore.solve_half_abs_linear_system!(c.ls, c.x, false)
    mul!(c.r, c.A, c.x)
    c.r .= c.b .- c.r
    mul!(c.q, c.A, c.r)
    nb = norm(c.b, Inf)
    return norm(c.q, Inf) <= c.tol * c.normK * (min(norm(c.x, Inf), T(1.0e6) * nb) + nb)
end

# Solve A x = b by plain `method` (:minres, :minares, or :split_minares_ar for MinAres stopped on
# the A-residual) on the split operator; x overwrites b.
function _split_solve!(method, ws, C::SplitOperator, b, bhat, rtol::T, itmax, normK = one(T)) where {T}
    copyto!(bhat, b)
    MadCore.solve_half_abs_linear_system!(C.ls, bhat, true)
    stop = method === :split_minares_ar ? SplitAResidualStop(C.A, C.ls, b, similar(b), similar(b), similar(b), T(normK), rtol) :
        SplitTrueResidualStop(C.A, C.ls, b, similar(b), similar(b), rtol)
    if method === :minres
        Krylov.minres!(ws, C, bhat; atol = zero(T), rtol = zero(T), etol = zero(T), conlim = T(Inf), itmax, callback = stop)
    else
        Krylov.minares!(ws, C, bhat; atol = zero(T), rtol = zero(T), Artol = zero(T), itmax, callback = stop)
    end
    copyto!(b, Krylov.solution(ws))
    MadCore.solve_half_abs_linear_system!(C.ls, b, false)
    return b
end

# LSQR/LSMR on K N, N = (LDLᵀ)⁻¹ the signed factorization of the shifted augmented matrix: both
# K and N are symmetric, so (K N)ᵀ = N K. The residual of K N z is the true residual of x = N z.
struct KNOperator{T, Op, LS, VT}
    A::Op
    ls::LS
    t::VT
end
Base.size(C::KNOperator) = size(C.A)
Base.size(C::KNOperator, i::Integer) = size(C.A, i)
Base.eltype(::KNOperator{T}) where {T} = T
function mul!(y::AbstractVector, C::KNOperator, z::AbstractVector)
    copyto!(C.t, z)
    MadCore.solve_linear_system!(C.ls, C.t)
    return mul!(y, C.A, C.t)
end
function mul!(y::AbstractVector, C::Adjoint{<:Any, <:KNOperator}, v::AbstractVector)
    K = parent(C)
    mul!(K.t, K.A, v)
    copyto!(y, K.t)
    return MadCore.solve_linear_system!(K.ls, y)
end
Base.adjoint(C::KNOperator) = Adjoint(C)

# Solve A x = b by LSQR/LSMR on K N, stopped when ‖r‖ ≤ rtol ‖b‖; x overwrites b.
function _kn_solve!(method, ws, C::KNOperator, b, rtol::T, itmax) where {T}
    if method === :cgls
        # CG on (K N)ᵀ K N = N K K N; its residual r = b - K N z is the true residual
        nb = norm(b)
        Krylov.cgls!(ws, C, b; atol = zero(T), rtol = zero(T), itmax, callback = w -> norm(w.r) <= rtol * nb)
    else
        kw = (; atol = zero(T), rtol = zero(T), btol = rtol, axtol = zero(T), etol = zero(T), conlim = T(Inf), itmax)
        method === :lsqr ? Krylov.lsqr!(ws, C, b; kw...) : Krylov.lsmr!(ws, C, b; kw...)
    end
    copyto!(b, Krylov.solution(ws))
    MadCore.solve_linear_system!(C.ls, b)
    return b
end
