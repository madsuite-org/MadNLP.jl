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

struct KrylovState{T, KKT <: AbstractKKTSystem{T}, Op, Prec, W, CNT <: MadNLPCounters} <: AbstractIterator{T}
    kkt::KKT
    op::Op
    prec::Prec
    workspace::W
    opt::KrylovOptions{T}
    cnt::CNT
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

# The operator's and the preconditioner's vectors keep the last product, which a product with
# `beta = 0` may not overwrite (a NaN left in them stays NaN): zero them, as in a new iterator.
function MadCore.reset!(it::KrylovState{T}) where {T}
    foreach(v -> fill!(full(v), zero(T)), (it.op.x, it.op.y, it.prec.x))
    return it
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
