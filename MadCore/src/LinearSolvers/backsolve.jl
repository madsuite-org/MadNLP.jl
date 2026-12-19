# The tolerances have the type `T` of the solver, which can be any `Real`
# (e.g. a `ForwardDiff.Dual`), not only a type that converts to `Float64`.
@kwdef mutable struct RichardsonOptions{T <: Real} <: AbstractOptions
    richardson_max_iter::Int = 10
    richardson_tol::T
    richardson_acceptable_tol::T
end

Base.convert(::Type{RichardsonOptions{T}}, opt::RichardsonOptions) where {T} =
    RichardsonOptions{T}(opt.richardson_max_iter, opt.richardson_tol, opt.richardson_acceptable_tol)

struct RichardsonIterator{T, KKT <: AbstractKKTSystem{T}, CNT <: MadNLPCounters} <: AbstractIterator{T}
    kkt::KKT
    opt::RichardsonOptions{T}
    cnt::CNT
    logger::MadNLPLogger
end

function RichardsonIterator(
    kkt::AbstractKKTSystem{T};
    opt = default_options(RichardsonIterator, sqrt(eps(T))),
    logger = MadNLPLogger(),
    cnt = MadNLPCounters()
) where {T}
    return RichardsonIterator{T, typeof(kkt), typeof(cnt)}(
        kkt, opt, cnt, logger
    )
end

default_options(::Type{RichardsonIterator}, tol) = RichardsonOptions(richardson_tol=tol^(5/4), richardson_acceptable_tol=tol^(5/8))

function solve_refine!(
    x::VT,
    iterator::R,
    b::VT,
    w::VT;
    max_iter_factor::Integer = 1,   # times richardson_max_iter (a retried factorization of the condensed system)
    ) where {T, VT, R <: RichardsonIterator{T}}
    @debug(iterator.logger, "Iterative solver initiated")

    residual_ratio = zero(T)

    fill!(full(x), zero(T))
    iterator.cnt.ir = 0
    copyto!(full(w), full(b))

    while true
        solve_kkt!(iterator.kkt, w)
        axpy!(one(T), full(w), full(x))
        copyto!(full(w), full(b))

        @timed_region iterator.cnt :kkt_mul_time mul!(w, iterator.kkt, x, -one(T), one(T))
        iterator.cnt.kkt_mul_cnt += 1

        # (‖w‖∞, ‖x‖∞, ‖b‖∞) in one reduction, so a GPU solve waits for the device once here;
        # ‖b‖∞ rides along instead of costing a wait of its own before the first backsolve
        norm_w, norm_x, norm_b = mapreduce(
            identity, (a, b) -> (max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
            Broadcast.broadcasted((w, x, b) -> (abs(w), abs(x), abs(b)), full(w), full(x), full(b));
            init = (zero(T), zero(T), zero(T)),
        )
        # a zero right-hand side has the zero solution
        if norm_b == zero(T)
            fill!(full(x), zero(T))
            residual_ratio = zero(T)
            break
        end
        residual_ratio = norm_w / (min(norm_x, 1.0e6 * norm_b) + norm_b)

        if mod(iterator.cnt.ir, 10) == 0
            @debug(iterator.logger, "iterator.cnt.ir ||res||")
        end
        @debug(iterator.logger, @sprintf("%4i %6.2e", iterator.cnt.ir, residual_ratio))
        iterator.cnt.ir += 1

        if (iterator.cnt.ir >= max_iter_factor * iterator.opt.richardson_max_iter) || (residual_ratio < iterator.opt.richardson_tol)
            break
        end
    end

    @debug(
        iterator.logger,
        @sprintf(
            "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
            iterator.cnt.ir, residual_ratio
        ),
    )

    return residual_ratio < iterator.opt.richardson_acceptable_tol
end

