abstract type AbstractOptions end

# Pass MadNLP current status to the user callback
abstract type AbstractUserCallbackStatus end
struct UserCallbackRegular <: AbstractUserCallbackStatus end
struct UserCallbackRestore <: AbstractUserCallbackStatus end
struct UserCallbackRobust <: AbstractUserCallbackStatus end

abstract type AbstractUserCallback end
# By default, the user callback is deactivated
struct NoUserCallback <: AbstractUserCallback end
function (cb::NoUserCallback)(solver, mode::AbstractUserCallbackStatus)
    return true
end
# Wraps any other callable `f(solver, mode)::Bool` given as `intermediate_callback`
struct FunctionUserCallback{F} <: AbstractUserCallback
    f::F
end
(cb::FunctionUserCallback)(solver, mode::AbstractUserCallbackStatus) = cb.f(solver, mode)


# MadNLPLogger
@kwdef mutable struct MadNLPLogger
    print_level::LogLevels = INFO
    file_print_level::LogLevels = INFO
    file::Union{IOStream,Nothing} = nothing
end

get_level(logger::MadNLPLogger) = logger.print_level
get_file_level(logger::MadNLPLogger) = logger.file_print_level
get_file(logger::MadNLPLogger) = logger.file
finalize(logger::MadNLPLogger) = logger.file != nothing && close(logger.file)

# Print a log line to standard output, in color `color` (256: no color) when stdout is a color
# terminal, as `printstyled` does. It writes to `Core.stdout` rather than `stdout`: the type of
# `stdout` is not known at compile time, so calls on it are dispatched at run time, which
# `juliac --trim` rejects (an `isa` check on it is fine). Both write to file descriptor 1, so
# `redirect_stdout` still captures the output.
function _log_stdout(str, color::Int)
    if color != 256 && Base.have_color === true && stdout isa Base.TTY
        print(Core.stdout, "\e[38;5;", color, "m", str, "\e[39m\n")
    else
        println(Core.stdout, str)
    end
    return nothing
end

for (name,level,color) in [(:trace,TRACE,7),(:debug,DEBUG,6),(:info,INFO,256),(:notice,NOTICE,256),(:warn,WARN,5),(:error,ERROR,9)]
    @eval begin
        macro $name(logger,str)
            gl = $get_level
            gfl= $get_file_level
            gf = $get_file
            l = $level
            c = $color
            io = gensym(:io)   # (the code is escaped: a plain name could shadow the caller's)
            code = quote
                if $gl($logger) <= $l
                    $_log_stdout($str, $c)
                end
                # a local variable, so that the `nothing` check narrows its type
                $io = $gf($logger)
                if $io !== nothing && $gfl($logger) <= $l
                    println($io, $str)
                end
            end
            esc(code)
        end
    end
end

# BLAS
# _ger! wraps ger! to dispatch on the data type.
_ger!(alpha::T, x::AbstractVector{T}, y::AbstractVector{T}, A::AbstractMatrix{T}) where T = BLAS.ger!(alpha, x, y, A)

# Similarly, _syr! wraps syr! to dispatch on the data type.
_syr!(uplo::Char, alpha::T, x::AbstractVector{T}, A::AbstractMatrix{T}) where T = BLAS.syr!(uplo, alpha, x, A)

# Similarly, _symv! wraps symv! and dispatch based on the data type
function _symv!(uplo::Char, alpha::T, A::AbstractMatrix{T}, x::AbstractVector{T}, beta::T, y::AbstractVector{T}) where T
    return BLAS.symv!(uplo, alpha, A, x, beta, y)
end

# Similarly, _syrk! wraps syrk! to dispatch on the data type.
function _syrk!(uplo::Char, trans::Char, alpha::T, A::AbstractMatrix{T}, beta::T, C::AbstractMatrix{T}) where T
    return BLAS.syrk!(uplo, trans, alpha, A, beta, C)
end

# Similarly, _trsm! wraps trsm! to dispatch on the data type.
function _trsm!(side::Char, uplo::Char, transa::Char, diag::Char, alpha::T, A::AbstractMatrix{T}, B::AbstractMatrix{T}) where T
    return BLAS.trsm!(side, uplo, transa, diag, alpha, A, B)
end

# Similarly, _dgmm! wraps dgmm! to dispatch on the data type.
function _dgmm!(side::Char, A::AbstractMatrix{T}, x::AbstractVector{T}, B::AbstractMatrix{T}) where T
    if side == 'L'
        copyto!(B, A)
        lmul!(Diagonal(x), B)
    elseif side == 'R'
        copyto!(B, A)
        rmul!(B, Diagonal(x))
    else
        error("Unsupported side = $side.")
    end
end

const blas_num_threads = Ref{Int}(1)
function set_blas_num_threads(n::Integer;permanent::Bool=false)
    permanent && (blas_num_threads[]=n)
    BLAS.set_num_threads(n)
end
macro blas_safe_threads(args...)
    code = quote
        set_blas_num_threads(1)
        Threads.@threads($(args...))
        set_blas_num_threads(blas_num_threads[])
    end
    return esc(code)
end

# unsafe wrap
"""
    _madnlp_unsafe_wrap(vec, n, shift = 1)

Return an array of length `n` that shares memory with `vec`, starting at index `shift`.
The caller must keep `vec` alive.
"""
function _madnlp_unsafe_wrap(vec::VT, n, shift = 1) where {VT}
    return unsafe_wrap(VT, pointer(vec,shift), n)
end

# Type definitions for noncontiguous views
const SubVector{Tv,VT, VI} = SubArray{Tv, 1, VT, Tuple{VI}, false}

"""
    ActiveOneTo(count::Base.RefValue{Int})

The range `1:count[]`, whose length follows `count`. A view `view(buffer, ActiveOneTo(count))` holds
the first `count[]` entries of `buffer`, its active entries, whatever `count[]` was when the view was
made: the bound index sets and the arrays sized by them change length within the capacity of their
buffers, without allocating and without rebuilding the views that index with them. On a GPU, a
kernel sees `Base.OneTo(count[])`.
"""
struct ActiveOneTo <: AbstractUnitRange{Int}
    count::Base.RefValue{Int}
end
Base.first(::ActiveOneTo) = 1
Base.last(r::ActiveOneTo) = r.count[]

# A view of the active entries of a buffer
const ActiveVector{T, VT} = SubArray{T, 1, VT, Tuple{ActiveOneTo}, true}

"""
    active_vector(buffer, count = Ref(length(buffer)))

Return the view of the first `count[]` entries of `buffer`, whose length follows `count`.
"""
function active_vector(buffer::AbstractVector, count::Base.RefValue{Int} = Ref(length(buffer)))
    # `SubArray` rather than `view`: on a GPU, `view` turns a contiguous range into an array of fixed length
    return SubArray(buffer, (ActiveOneTo(count),))
end

# The copy that a view or a broadcast takes of indices that may share memory with its destination: of
# the whole buffer, with the same count. The generic method for views is not inferred for
# `ActiveOneTo`, which `juliac --trim` needs.
Base.unaliascopy(v::ActiveVector{T, VT}) where {T, VT <: Array} = SubArray(copy(parent(v)), parentindices(v))

"""
    active_count(v::ActiveVector)

Return the `Ref` that holds the number of active entries of `v`, shared by the views made with it.
"""
active_count(v::ActiveVector) = parentindices(v)[1].count

"""
    active_capacity(v::ActiveVector)

Return the most entries `v` can hold: the length of its buffer.
"""
active_capacity(v::ActiveVector) = length(parent(v))

"""
    active_indices(ind, capacity = length(ind))

Return an [`ActiveVector`](@ref) whose buffer has room for `capacity` indices, holding `ind`.
"""
function active_indices(ind::AbstractVector{Int}, capacity::Int = length(ind))
    buffer = fill!(similar(ind, capacity), 0)
    copyto!(buffer, 1, ind, 1, length(ind))
    return active_vector(buffer, Ref(length(ind)))
end

"""
    similar_active(::Type{VT}, ind::ActiveVector)

Return an [`ActiveVector`](@ref) with a buffer of type `VT` and the capacity of `ind`, whose
length follows that of `ind`: an array sized by the bound index set `ind`.
"""
similar_active(::Type{VT}, ind::ActiveVector) where {VT} = active_vector(VT(undef, active_capacity(ind)), active_count(ind))

"""
    refill_active!(ind::ActiveVector, masks...; split = nothing)

Refill the index set `ind` with the positions at which the masks are `true`, mask after mask:
the positions in a mask are shifted by the lengths of the masks before it, as in the
concatenation of the masks. A mask is a vector of `Bool`s or a lazy broadcast. The positions must
fit in the capacity of `ind`. If `split` is a `Ref`, it is set to the number of positions found in
the first mask. On the CPU, `refill_active!` does not allocate.
"""
function refill_active!(ind::ActiveVector, mask, masks...; split = nothing)
    buffer = parent(ind)
    k = offset = 0
    for (j, mask) in enumerate((mask, masks...))
        found = findall(Broadcast.materialize(mask))
        nfound = length(found)
        k + nfound <= length(buffer) || throw(ArgumentError("refill_active!: more positions than the capacity $(length(buffer))"))
        view(buffer, (k + 1):(k + nfound)) .= found .+ offset
        k += nfound
        offset += length(mask)
        j == 1 && split !== nothing && (split[] = k)
    end
    active_count(ind)[] = k
    return ind
end
function refill_active!(ind::ActiveVector{Int, Vector{Int}}, mask, masks...; split = nothing)
    k = _refill!(parent(ind), 0, 0, mask)
    split === nothing || (split[] = k)
    active_count(ind)[] = _refill!(parent(ind), k, length(mask), masks...)
    return ind
end
_refill!(buffer, k, offset) = k
function _refill!(buffer, k, offset, mask, masks...)
    for i in eachindex(mask)
        if @inbounds mask[i]
            k < length(buffer) || throw(ArgumentError("refill_active!: more positions than the capacity $(length(buffer))"))
            @inbounds buffer[k += 1] = i + offset
        end
    end
    return _refill!(buffer, k, offset + length(mask), masks...)
end

"""
    ActiveRefills(template, len)

Refills of index sets, by `refill_active!(refills, ind, masks...; split)`, whose counts are known
once [`finish_refills!`](@ref) is called: on a GPU, read together in one transfer rather than one
per index set; on the CPU, each refill is done at once. `len` bounds the total length of the masks
of a refill, and `template` gives the array type.
"""
struct ActiveRefills{VI}
    blocks::VI    # per block of positions, the number found, then the number in the blocks before
    found::VI     # per refill, the number of positions found, and of those in the first mask
    host::Vector{Int}
    # per refill, the count and the capacity of its index set, and where its split goes
    counts::Vector{Base.RefValue{Int}}
    capacities::Vector{Int}
    splits::Vector{Base.RefValue{Int}}
    nowhere::Base.RefValue{Int}  # the split of a refill without one
    pending::Base.RefValue{Int}
end
# The most refills between two `finish_refills!`, and the positions per block on a GPU
const _MAX_REFILLS = 8
const _REFILL_BLOCK = 256
function ActiveRefills(template::AbstractVector, len::Int)
    blocks = fill!(similar(template, Int, cld(len, _REFILL_BLOCK) + 1), 0)
    found = fill!(similar(template, Int, 2 * _MAX_REFILLS), 0)
    nowhere = Ref(0)
    return ActiveRefills(
        blocks, found, zeros(Int, 2 * _MAX_REFILLS),
        fill(nowhere, _MAX_REFILLS), zeros(Int, _MAX_REFILLS), fill(nowhere, _MAX_REFILLS), nowhere, Ref(0),
    )
end

refill_active!(::ActiveRefills, ind::ActiveVector, masks...; split = nothing) = refill_active!(ind, masks...; split)

"""
    finish_refills!(refills::ActiveRefills)

Set the counts of the index sets refilled with `refills` since the last call.
"""
finish_refills!(::ActiveRefills) = nothing

# An index set with room for `capacity` indices, none of them active
empty_active(template, capacity) = active_vector(fill!(similar(template, Int, capacity), 0), Ref(0))

"""
    AbstractTimer

Accumulates the time spent in a code region into a `Float64` field of
`MadNLPCounters`. A timer implements [`timer_start!`](@ref),
[`timer_stop!`](@ref) and [`timer_flush!`](@ref); [`create_timer`](@ref)
picks the timer for a vector type. Regions may nest. The timer keeps the start
marks itself, so its calls do not allocate. `MadNLPCounters` stores the timer with
its concrete type, so the calls are also dispatched statically. `timer_stop!` also takes the phase the region runs in, whose field
it subtracts the region's time from (see [`@phase_region`](@ref)), and a timer may
define `_reset_timer!` to drop regions left open by an exception.
"""
abstract type AbstractTimer end

# seconds on the monotonic clock
_now() = 1.0e-9 * time_ns()

# Copy every field of `src` into `dst`, of the same mutable type: `dst` takes `src`'s state in place.
# Generated, so that every field access is static.
@generated function _copyto_fields!(dst::T, src::T) where {T}
    copies = [:(setfield!(dst, $(QuoteNode(f)), getfield(src, $(QuoteNode(f))))) for f in fieldnames(T)]
    return :($(copies...); dst)
end

"""
    WallTimer <: AbstractTimer

Measures host wall-clock time with the monotonic nanosecond clock. Used for host arrays,
where every region has finished when it returns.
"""
struct WallTimer <: AbstractTimer
    starts::Vector{Float64}
end
WallTimer() = WallTimer(Float64[])

"""
    timer_start!(timer::AbstractTimer)

Mark the start of a timed region.
"""
timer_start!(timer::WallTimer) = (push!(timer.starts, _now()); nothing)

"""
    timer_stop!(timer::AbstractTimer, cnt::MadNLPCounters, ::Val{field}, parent::Symbol = :none)

Mark the end of the innermost open region, add its duration to `getfield(cnt, field)`
and, unless `parent` is `:none`, subtract it from `getfield(cnt, parent)` (the phase the
region runs in, see [`@phase_region`](@ref)). A timer for asynchronous devices may do so
later, in a subsequent call or in [`timer_flush!`](@ref).
"""
function timer_stop!(timer::WallTimer, cnt, ::Val{field}, parent::Symbol = :none) where {field}
    d = _now() - pop!(timer.starts)
    setfield!(cnt, field, getfield(cnt, field) + d)
    parent === :none || _subtract_time!(cnt, parent, d)
    return
end

_subtract_time!(cnt, field::Symbol, d) = setfield!(cnt, field, getfield(cnt, field)::Float64 - d)

"""
    timer_flush!(timer::AbstractTimer, cnt::MadNLPCounters)

Add every pending duration to `cnt`, waiting for the device if needed.
"""
timer_flush!(::WallTimer, cnt) = nothing

"""
    create_timer(::Type{VT})

Return the [`AbstractTimer`](@ref) used for a solver working on vectors of type `VT`.
"""
create_timer(::Type{VT}) where {VT} = WallTimer()

"""
    @timed_region cnt field ex

Evaluate `ex` and add the time it takes to `getfield(cnt, field)` with
`cnt.timer`. `field` is a literal `Symbol`. Returns the value of `ex`. Inside a
[`@phase_region`](@ref), the time is taken out of the phase.
"""
macro timed_region(cnt, field, ex)
    return quote
        local _cnt = $(esc(cnt))
        local _depth = (_cnt.region_depth += 1)
        timer_start!(_cnt.timer)
        local _val = $(esc(ex))
        _cnt.region_depth -= 1
        timer_stop!(_cnt.timer, _cnt, Val($(esc(field))), _phase_of(_cnt, _depth))
        _val
    end
end

"""
    @phase_region cnt field ex

Like [`@timed_region`](@ref), for a phase of the algorithm: `getfield(cnt, field)` gets the
time of `ex` without the regions directly inside it (evaluations, linear algebra, inner
phases), which count in their own fields. So the phases and the regions they contain add up
to the solve time without counting anything twice.
"""
macro phase_region(cnt, field, ex)
    return quote
        local _cnt = $(esc(cnt))
        local _depth = (_cnt.region_depth += 1)
        push!(_cnt.phases, ($(esc(field)), _depth))
        timer_start!(_cnt.timer)
        local _val = $(esc(ex))
        pop!(_cnt.phases)
        _cnt.region_depth -= 1
        timer_stop!(_cnt.timer, _cnt, Val($(esc(field))), _phase_of(_cnt, _depth))
        _val
    end
end

# Regions left open by an exception that ended an earlier solve are dropped, unmeasured.
function _reset_regions!(cnt)
    cnt.region_depth = 0
    empty!(cnt.phases)
    _reset_timer!(cnt.timer)
    return
end
_reset_timer!(::AbstractTimer) = nothing
_reset_timer!(timer::WallTimer) = (empty!(timer.starts); nothing)

# the phase a region at depth `depth` is directly inside, or :none
function _phase_of(cnt, depth::Int)
    isempty(cnt.phases) && return :none
    field, d = last(cnt.phases)
    return d == depth - 1 ? field : :none
end

# `TM` is the timer type, so that timer calls in the timed regions are dispatched statically.
@kwdef mutable struct MadNLPCounters{TM <: AbstractTimer}
    k::Int = 0 # total iteration counter
    l::Int = 0 # backtracking line search counter
    t::Int = 0 # restoration phase counter
    ir::Int = 0 # iterative refinement counter
    tiny_step::Bool = false # the last accepted step was tiny relative to the iterate

    start_time::Float64 # seconds on the monotonic clock (_now)
    timer::TM = WallTimer()
    region_depth::Int = 0                                   # open timed regions
    phases::Vector{Tuple{Symbol, Int}} = Tuple{Symbol, Int}[]  # open phases and their depths

    linear_solver_time::Float64 = 0.0 # build_kkt_time + symbolic_time + factorization_time + solve_time
    build_kkt_time::Float64 = 0.0
    symbolic_time::Float64 = 0.0 # reordering and symbolic factorization (see analyze!)
    factorization_time::Float64 = 0.0
    solve_time::Float64 = 0.0 # includes triangular_solve_time and kkt_mul_time
    triangular_solve_time::Float64 = 0.0
    kkt_mul_time::Float64 = 0.0
    eval_function_time::Float64 = 0.0 # sum of the eval_*_time fields below
    eval_obj_time::Float64 = 0.0
    eval_grad_time::Float64 = 0.0
    eval_cons_time::Float64 = 0.0
    eval_jac_time::Float64 = 0.0
    eval_hess_time::Float64 = 0.0

    # phases of the algorithm, each without the evaluations and linear algebra inside it
    initialize_time::Float64 = 0.0  # initialize! (starting point, initial duals)
    convergence_time::Float64 = 0.0 # residuals, printing, termination tests
    barrier_time::Float64 = 0.0     # barrier parameter update
    step_setup_time::Float64 = 0.0  # diagonal and right-hand side of the KKT system
    inertia_time::Float64 = 0.0     # inertia correction around its factorizations and solves
    line_search_time::Float64 = 0.0 # step bounds, trial points, acceptance tests
    update_time::Float64 = 0.0      # update of the primal-dual iterate
    restoration_time::Float64 = 0.0 # restoration and feasibility phases
    solver_time::Float64 = 0.
    total_time::Float64 = 0.
    init_time::Float64 = 0.

    obj_cnt::Int = 0
    obj_grad_cnt::Int = 0
    con_cnt::Int = 0
    con_jac_cnt::Int = 0
    lag_hess_cnt::Int = 0

    factorization_cnt::Int = 0
    symbolic_cnt::Int = 0
    backsolve_cnt::Int = 0 # iterative refinement steps
    triangular_solve_cnt::Int = 0 # solve_linear_system! calls with the factors
    kkt_mul_cnt::Int = 0 # products with the KKT matrix in iterative refinement

    t1::Float64 = 0.
    t2::Float64 = 0.
    t3::Float64 = 0.
    t4::Float64 = 0.
    t5::Float64 = 0.
    t6::Float64 = 0.
    t7::Float64 = 0.
    t8::Float64 = 0.

    restoration_cnt::Int = 0 # entries in a restoration or feasibility phase
    acceptable_cnt::Int = 0
    unsuccessful_iterate::Int = 0
    restoration_fail_count::Int = 0
end

# In place, since the iterator (`RichardsonIterator`, `KrylovState`) and the `LinearSolverBarrier`
# (`attach_counters!`) hold this object; the timer, chosen by array type at construction, is kept.
reset!(cnt::MadNLPCounters; start_time = _now()) =
    _copyto_fields!(cnt, MadNLPCounters(; start_time, timer = cnt.timer, phases = empty!(cnt.phases)))

"""
    timing_callbacks(solver::AbstractMadNLPSolver; ntrials=10)

Return the average timings spent in each callback for `ntrials` different trials.
Results are returned inside a named-tuple.

"""
function timing_callbacks(ips; ntrials=10)
    t_f, t_c, t_g, t_j, t_h = (0.0, 0.0, 0.0, 0.0, 0.0)
    for _ in 1:ntrials
        t_f += @elapsed eval_f_wrapper(ips, get_x(ips))
        t_c += @elapsed eval_cons_wrapper!(ips, get_c(ips), get_x(ips))
        t_g += @elapsed eval_grad_f_wrapper!(ips, get_f(ips),get_x(ips))
        t_j += @elapsed eval_jac_wrapper!(ips, get_kkt(ips), get_x(ips))
        t_h += @elapsed eval_lag_hess_wrapper!(ips, get_kkt(ips), get_x(ips), get_y(ips))
    end
    return (
        time_eval_objective   = t_f / ntrials,
        time_eval_constraints = t_c / ntrials,
        time_eval_gradient    = t_g / ntrials,
        time_eval_jacobian    = t_j / ntrials,
        time_eval_hessian     = t_h / ntrials,
    )
end

"""
    timing_linear_solver(solver::AbstractMadNLPSolver; ntrials=10)

Return the average timings spent in the linear solver for `ntrials` different trials.
Results are returned inside a named-tuple.

"""
function timing_linear_solver(ips; ntrials=10)
    t_build, t_factorize, t_backsolve = (0.0, 0.0, 0.0)
    for _ in 1:ntrials
        t_build     += @elapsed build_kkt!(get_kkt(ips))
        t_factorize += @elapsed factorize_kkt!(get_kkt(ips))
        t_backsolve += @elapsed solve_kkt!(get_kkt(ips), get_d(ips))
    end
    return (
        time_build_kkt = t_build / ntrials,
        time_factorization = t_factorize / ntrials,
        time_backsolve = t_backsolve / ntrials,
    )
end

"""
    timing_madnlp(solver::AbstractMadNLPSolver; ntrials=10)

Return the average time spent in the callbacks and in the linear solver,
for `ntrials` different trials.

Results are returned as a named-tuple.

"""
function timing_madnlp(ips; ntrials=10)
    return (
        time_linear_solver=timing_linear_solver(ips; ntrials=ntrials),
        time_callbacks=timing_callbacks(ips; ntrials=ntrials),
    )
end
