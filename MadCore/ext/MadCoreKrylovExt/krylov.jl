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
    workspace = method === :minres ? Krylov.MinresWorkspace(op.n, op.n, VT) :
        method === :gmres ? Krylov.GmresWorkspace(op.n, op.n, VT; memory = opt.krylov_memory) : Krylov.MinaresWorkspace(op.n, op.n, VT)
    return MinaresState(method, kkt, op, prec, workspace, VT(undef, op.n), convert(KrylovOptions{T}, opt), cnt, logger)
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
    for _ in 1:it.opt.krylov_max_cycles
        reduce_rhs!(it.kkt, w)
        copyto!(it.rhs, primal_dual(w))
        _symsolve!(it.method, it.workspace, it.op, it.rhs, it.prec, T(it.opt.krylov_tol), max_iter_factor * it.opt.krylov_max_iter)
        copyto!(primal_dual(w), Krylov.solution(it.workspace))
        finish_aug_solve!(it.kkt, w)
        full(x) .+= full(w)
        it.cnt.ir += Krylov.iteration_count(it.workspace)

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
