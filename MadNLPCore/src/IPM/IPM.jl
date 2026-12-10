include("types.jl")
include("options.jl")

mutable struct MadNLPSolver{
    T,
    VT <: AbstractVector{T},
    VI <: AbstractVector{Int},
    KKTSystem <: AbstractKKTSystem{T},
    Model <: AbstractNLPModel{T,VT},
    CB <: AbstractCallback{T},
    Iterator <: AbstractIterator{T},
    IC <: AbstractInertiaCorrector,
    KKTVec <: AbstractKKTVector{T, VT},
        ICB,
        BU <: AbstractBarrierUpdate{T},
        CNT <: MadNLPCounters,
    } <: AbstractMadNLPSolver{T}

    nlp::Model
    cb::CB
    kkt::KKTSystem

    opt::MadNLPOptions{T}
    barrier::BU   # opt.barrier with its concrete type, so that the barrier update is dispatched statically
    cnt::CNT
    logger::MadNLPLogger

    n::Int # number of variables (after reformulation)
    m::Int # number of cons

    x::PrimalVector{T, VT, ActiveVector{Int, VI}} # primal (after reformulation)
    y::VT # dual
    zl::PrimalVector{T, VT, ActiveVector{Int, VI}} # dual (after reformulation)
    zu::PrimalVector{T, VT, ActiveVector{Int, VI}} # dual (after reformulation)
    xl::PrimalVector{T, VT, ActiveVector{Int, VI}} # primal lower bound (after reformulation)
    xu::PrimalVector{T, VT, ActiveVector{Int, VI}} # primal upper bound (after reformulation)

    obj_val::T
    f::PrimalVector{T, VT, ActiveVector{Int, VI}}
    c::VT

    jacl::VT

    d::KKTVec
    p::KKTVec

    _w1::KKTVec
    _w2::KKTVec
    _w3::KKTVec
    _w4::KKTVec

    x_trial::PrimalVector{T, VT, ActiveVector{Int, VI}}
    c_trial::VT
    obj_val_trial::T

    c_slk::SubVector{T,VT,VI}
    rhs::VT

    ind_ineq::VI
    ind_fixed::ActiveVector{Int, VI}
    ind_llb::ActiveVector{Int, VI}
    ind_uub::ActiveVector{Int, VI}

    x_lr::SubVector{T, VT, ActiveVector{Int, VI}}
    x_ur::SubVector{T, VT, ActiveVector{Int, VI}}
    xl_r::SubVector{T, VT, ActiveVector{Int, VI}}
    xu_r::SubVector{T, VT, ActiveVector{Int, VI}}
    zl_r::SubVector{T, VT, ActiveVector{Int, VI}}
    zu_r::SubVector{T, VT, ActiveVector{Int, VI}}
    dx_lr::SubVector{T, VT, ActiveVector{Int, VI}}
    dx_ur::SubVector{T, VT, ActiveVector{Int, VI}}
    x_trial_lr::SubVector{T, VT, ActiveVector{Int, VI}}
    x_trial_ur::SubVector{T, VT, ActiveVector{Int, VI}}

    iterator::Iterator

    inf_pr::T
    inf_du::T
    inf_compl::T
    inf_compl_mu::T

    theta_min::T
    theta_max::T
    mu::T
    tau::T

    alpha::T
    alpha_z::T
    ftype::String

    del_w::T
    del_w_last::T
    del_c::T

    filter::Vector{Tuple{T,T}}

    inertia_corrector::IC
    RR::Union{Nothing,RobustRestorer{T,VT}}
    watchdog::Union{Nothing, WatchdogState{T, VT}}
    barrier_state::AdaptiveBarrierState
    intermediate_callback::ICB
    status::Status
    output::Dict
end

# Fields of `MadNLPSolver` beyond `MadCore.SOLVER_FIELDS`, with their getters and setters.
const NLP_SOLVER_FIELDS = (
    :_w3, :_w4, :x_trial, :c_trial, :obj_val_trial, :c_slk, :x_trial_lr, :x_trial_ur,
    :iterator, :inf_compl_mu, :tau, :alpha, :alpha_z, :del_w_last, :inertia_corrector,
    :barrier, :barrier_state,
    :intermediate_callback, :output,
)

define_solver_accessors(@__MODULE__, MadNLPSolver, NLP_SOLVER_FIELDS)

include("kernels.jl")
define_solver_accessors(@__MODULE__, MadNLPSolver, FILTER_FIELDS)
include("restoration.jl")
include("feasibility.jl")
include("inertiacorrector.jl")
include("barrier.jl")


"""
    MadNLPSolver(nlp::AbstractNLPModel{T, VT}; options...) where {T, VT}

Instantiate a new `MadNLPSolver` associated to the nonlinear program
`nlp::AbstractNLPModel`. The options are passed as optional arguments.

The constructor allocates all the memory required in the interior-point
algorithm, so the main algorithm remains allocation free.

"""
function MadNLPSolver(nlp::AbstractNLPModel; kwargs...)
    return build_solver(nlp, load_options(nlp; kwargs...))
end

# The solver for loaded options. Separate from the keyword constructor so that it is
# compiled once per model and option types, not again for every set of keyword names and
# value types a caller passes.
function build_solver(nlp::AbstractNLPModel, options::NamedTuple)
    o = options.interior_point
    return build_solver(
        nlp, options, o.callback, o.kkt_system, o.linear_solver, o.iterator, o.inertia_correction_method,
        o.hessian_approximation, o.fixed_variable_treatment, o.equality_treatment;
        kkt_options = (; o.kkt_options..., factorization_options(o)...),
        barrier = o.barrier,
    )
end

"""
    build_solver(nlp, options, callback, kkt_system, linear_solver, iterator, inertia_correction_method,
                 hessian_approximation, fixed_variable_treatment, equality_treatment;
                 kkt_options = (;), barrier = options.interior_point.barrier)

Build a [`MadNLPSolver`](@ref) from loaded `options`, with the component types passed as
arguments. When these types are known at compile time, the type of the solver and of `solve!`
are fully inferred, as `juliac --trim` requires. [`MadNLPSolver(nlp; options...)`](@ref) cannot
offer this, because the options store the types as run-time values.

`kkt_options` are passed to the KKT system's constructor, replacing
`options.interior_point.kkt_options` and the factorization options (`kkt_scaler`,
`primal_shift`, `dual_shift`, `kkt_ordering`). `barrier` replaces the barrier update in the
options; passing it explicitly gives the solver its concrete type.
"""
function build_solver(
        nlp::AbstractNLPModel{T, VT}, options::NamedTuple,
        ::Type{CB}, ::Type{KKT}, ::Type{LS}, ::Type{IT}, ::Type{ICM}, ::Type{HA}, ::Type{FVT}, ::Type{EQT};
        kkt_options::NamedTuple = (;),
        barrier::AbstractBarrierUpdate = options.interior_point.barrier,
    ) where {T, VT, CB, KKT, LS, IT, ICM, HA, FVT, EQT}

    ipm_opt = options.interior_point
    logger = options.logger
    is_supported(LS, T) ||
        error("[options] The linear solver $(LS) does not support $T.\n"*
              "Please choose one that does, e.g. linear_solver = LDLSolver, which supports any AbstractFloat.")

    cnt = MadNLPCounters(start_time = _now(), timer = create_timer(VT))
    _check_bounds(nlp, options.interior_point.bound_relax_factor)
    cb = create_callback(CB, nlp, FVT, EQT)
    # The callback type depends on the model's data (whether it has fixed variables), so it is not
    # known at compile time. Building the rest in a separate function (a function barrier) lets
    # the compiler infer it for each possible callback type.
    return _build_solver(nlp, cb, cnt, options, KKT, LS, IT, ICM, HA; kkt_options, barrier)
end

function _build_solver(
        nlp::AbstractNLPModel{T, VT}, cb::AbstractCallback, cnt::MadNLPCounters, options::NamedTuple,
        ::Type{KKT}, ::Type{LS}, ::Type{IT}, ::Type{ICM}, ::Type{HA};
        kkt_options::NamedTuple, barrier::AbstractBarrierUpdate,
    ) where {T, VT, KKT, LS, IT, ICM, HA}
    ipm_opt = options.interior_point
    logger = options.logger

    # generic options
    ipm_opt.disable_garbage_collector &&
        (GC.enable(false); @warn(logger,"Julia garbage collector is temporarily disabled"))
    set_blas_num_threads(ipm_opt.blas_num_threads; permanent=true)
    @trace(logger,"Initializing variables.")

    _check_holds(ipm_opt.kkt_system, cb)
    ind_lb = cb.ind_lb
    ind_ub = cb.ind_ub

    ns = length(cb.ind_ineq)
    nx = n_variables(cb)
    n = nx+ns
    m = n_constraints(cb)

    @trace(logger,"Initializing KKT system.")
    kkt = create_kkt_system(KKT, cb, LS, HA, options.linear_solver, ipm_opt.quasi_newton_options; kkt_options...)

    hasproperty(kkt, :linear_solver) && attach_counters!(kkt.linear_solver, cnt)

    @trace(logger,"Initializing iterative solver.")
    iterator = IT(kkt; cnt = cnt, logger = logger, opt = options.iterative_refinement)

    x = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    xl = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    xu = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    zl = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    zu = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    f = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    x_trial = PrimalVector(VT, nx, ns, ind_lb, ind_ub)

    d = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)
    p = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)
    _w1 = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)
    _w2 = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)
    _w3 = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)
    _w4 = UnreducedKKTVector(VT, n, m, ind_lb, ind_ub)

    jacl = VT(undef,n)
    c_trial = VT(undef, m)
    y = VT(undef, m)
    c = VT(undef, m)
    rhs = VT(undef, m)

    c_slk = @inbounds(view(c, cb.ind_ineq))
    x_lr = @inbounds(view(full(x), cb.ind_lb))
    x_ur = @inbounds(view(full(x), cb.ind_ub))
    xl_r = @inbounds(view(full(xl), cb.ind_lb))
    xu_r = @inbounds(view(full(xu), cb.ind_ub))
    zl_r = @inbounds(view(full(zl), cb.ind_lb))
    zu_r = @inbounds(view(full(zu), cb.ind_ub))
    x_trial_lr = @inbounds(view(full(x_trial), cb.ind_lb))
    x_trial_ur = @inbounds(view(full(x_trial), cb.ind_ub))
    dx_lr = @inbounds(view(d.xp, cb.ind_lb)) # TODO
    dx_ur = @inbounds(view(d.xp, cb.ind_ub)) # TODO

    inertia_correction_method = if ICM == InertiaAuto
        is_inertia(kkt.linear_solver)::Bool ? InertiaBased : InertiaFree
    else
        ICM
    end

    inertia_corrector = build_inertia_corrector(
        inertia_correction_method,
        VT,
        n, m, ind_lb, ind_ub
    )

    cnt.init_time = _now() - cnt.start_time

    return MadNLPSolver(
        nlp, cb, kkt,
        ipm_opt, barrier, cnt, options.logger,
        n, m,
        x, y, zl, zu, xl, xu,
        zero(T), f, c,
        jacl,
        d, p,
        _w1, _w2, _w3, _w4,
        x_trial, c_trial, zero(T), c_slk, rhs,
        cb.ind_ineq, cb.ind_fixed, cb.ind_llb, cb.ind_uub,
        x_lr, x_ur, xl_r, xu_r, zl_r, zu_r, dx_lr, dx_ur, x_trial_lr, x_trial_ur,
        iterator,
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T),
        " ",
        zero(T), zero(T), zero(T),
        Tuple{T, T}[],
        inertia_corrector, nothing, nothing, AdaptiveBarrierState(),
        options.intermediate_callback,
        INITIAL, Dict(),
    )

end

include("line_search.jl")
include("solver.jl")

# HoldFixed and HoldEquality need a KKT system that holds variables or slacks
function _check_holds(kkt_system, cb)
    if cb.fixed_handler isa HoldFixed && !holds_variables(kkt_system)
        throw(ArgumentError("fixed_variable_treatment = HoldFixed is not supported by $kkt_system"))
    end
    if cb.equality_handler isa HoldEquality && !holds_slacks(kkt_system)
        throw(ArgumentError("equality_treatment = HoldEquality is not supported by $kkt_system"))
    end
    return
end
