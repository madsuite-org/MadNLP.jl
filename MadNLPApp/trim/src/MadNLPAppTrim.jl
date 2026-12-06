"""
    MadNLPAppTrim

MadNLPApp's C entry points (`madnlp_solve`, and `cnlp_solve` of the cnlp solver interface)
in a form that compiles with `juliac --trim=safe`: the solver is built with its component
types fixed (sparse augmented KKT system, LDLFactorizations, Richardson refinement), as in
`MadNLPCore/test/trim`, and the options a caller can set are a fixed set of scalars. CPU only.
"""
module MadNLPAppTrim

using MadCore, MadNLPCore, NLPModels, LDLFactorizations
import CNLPLib
using CNLPLib: CNLPProblem, CNLPResult, ProblemModel

const Model = ProblemModel{Vector{Float64}, Vector{Int}}
const VERSION_STRING = "0.1.0-trim"

# The options this build accepts. Other keys are refused, so that a caller learns that an
# option was not applied.
mutable struct Options
    tol::Float64
    acceptable_tol::Float64
    max_iter::Int
    max_wall_time::Float64
    print_level::MadCore.LogLevels
end
Options() = Options(1.0e-8, 1.0e-6, 3000, 1.0e6, MadCore.INFO)

function print_level(v::String)
    n = tryparse(Int, v)
    n === nothing || return n == 0 ? MadCore.ERROR : MadCore.LogLevels(n)
    u = uppercase(v)
    for l in instances(MadCore.LogLevels)
        string(l) == u && return l
    end
    return nothing
end

# `nothing`, or the message for the first option that could not be applied
function set_option!(o::Options, k::String, v::String)
    if k == "tol" || k == "acceptable_tol" || k == "max_wall_time"
        x = tryparse(Float64, v)
        x === nothing && return string("invalid option: ", k, "=", v, " (a number)")
        k == "tol" ? (o.tol = x) : k == "acceptable_tol" ? (o.acceptable_tol = x) : (o.max_wall_time = x)
    elseif k == "max_iter"
        n = tryparse(Int, v)
        n === nothing && return string("invalid option: ", k, "=", v, " (an integer)")
        o.max_iter = n
    elseif k == "print_level"
        l = print_level(v)
        l === nothing && return string("invalid option: print_level=", v)
        o.print_level = l
    elseif k == "sb"
        # Ipopt's banner switch, accepted and ignored
    else
        return string("unsupported option in the trimmed build: ", k)
    end
    return nothing
end

function solver(nlp::Model, o::Options)
    T = Float64
    barrier = MadNLPCore.MonotoneUpdate(o.tol, T(10))
    opt = MadNLPCore.MadNLPOptions{T}(;
        tol = o.tol, acceptable_tol = o.acceptable_tol, max_iter = o.max_iter, max_wall_time = o.max_wall_time,
        callback = MadCore.SparseCallback, kkt_system = MadCore.SparseKKTSystem, linear_solver = LDLSolver,
        print_level = o.print_level, barrier,
    )
    options = (
        interior_point = opt,
        linear_solver = MadCore.default_options(LDLSolver),
        iterative_refinement = MadCore.default_options(MadCore.RichardsonIterator, o.tol),
        logger = MadCore.MadNLPLogger(print_level = o.print_level, file_print_level = MadCore.ERROR),
        intermediate_callback = MadCore.NoUserCallback(),
    )
    return MadNLPCore.build_solver(
        nlp, options, MadCore.SparseCallback, MadCore.SparseKKTSystem, LDLSolver, MadCore.RichardsonIterator,
        MadNLPCore.InertiaAuto, MadCore.ExactHessian, MadCore.MakeParameter, MadCore.EnforceEquality;
        kkt_options = (; linear_solver_barrier = Val(false)), barrier,
    )
end

function status_of(s::MadCore.Status)
    s == MadCore.SOLVE_SUCCEEDED && return CNLPLib.CNLP_SOLVED
    s == MadCore.SOLVED_TO_ACCEPTABLE_LEVEL && return CNLPLib.CNLP_ACCEPTABLE
    s == MadCore.INFEASIBLE_PROBLEM_DETECTED && return CNLPLib.CNLP_INFEASIBLE
    s == MadCore.DIVERGING_ITERATES && return CNLPLib.CNLP_UNBOUNDED
    s == MadCore.MAXIMUM_ITERATIONS_EXCEEDED && return CNLPLib.CNLP_ITERATION_LIMIT
    s == MadCore.MAXIMUM_WALLTIME_EXCEEDED && return CNLPLib.CNLP_TIME_LIMIT
    return CNLPLib.CNLP_ERROR
end

# The cnlp result writers of CNLPLib (`set_result!`, `set_failure!`), with the 128-byte status
# text built as an `NTuple{128, UInt8}` (CNLPLib's `ntuple(f, 128)` is not inferred to a fixed
# length, which `--trim=safe` rejects).
text128(s::String) = (b = codeunits(s); ntuple(i -> i < 128 && i <= length(b) ? b[i] : 0x00, Val(128)))

function set_result!(result::Ptr{CNLPResult}, m::Model, x::Vector{Float64}, y::Vector{Float64},
                     zl::Vector{Float64}, zu::Vector{Float64}, objective::Float64, status::Int64,
                     iterations::Int64, message::String)
    r = unsafe_load(result)
    s = m.meta.minimize ? 1.0 : -1.0
    for i in 1:m.meta.nvar
        unsafe_store!(r.x, x[i], i)
        unsafe_store!(r.zl, s * zl[i], i)
        unsafe_store!(r.zu, s * zu[i], i)
    end
    for i in 1:m.meta.ncon
        unsafe_store!(r.y, s * y[i], i)
    end
    unsafe_store!(result, CNLPResult(r.x, r.y, r.zl, r.zu, objective, status, iterations, text128(message)))
    return nothing
end

function set_failure!(result::Ptr{CNLPResult}, message::String)
    r = unsafe_load(result)
    unsafe_store!(result, CNLPResult(r.x, r.y, r.zl, r.zu, NaN, Int64(CNLPLib.CNLP_ERROR), Int64(-1), text128(message)))
    return nothing
end

"""
    c_solve(problem, nopt, keys, vals, result) -> Int64

0 when the solver ran, 1 for an invalid option, 2 for a failure (the reason in `result`).
"""
function c_solve(problem::Ptr{CNLPProblem}, nopt::Int64, keys::Ptr{Ptr{UInt8}}, vals::Ptr{Ptr{UInt8}}, result::Ptr{CNLPResult})::Int64
    o = Options()
    for k in 1:nopt
        msg = set_option!(o, unsafe_string(unsafe_load(keys, k)), unsafe_string(unsafe_load(vals, k)))
        if msg !== nothing
            set_failure!(result, msg)
            return Int64(1)
        end
    end
    rc = Int64(0)
    try
        m = ProblemModel(problem)::Model
        s = MadNLPCore.solve!(solver(m, o))
        set_result!(
            result, m, s.solution, s.multipliers, s.multipliers_L, s.multipliers_U,
            s.objective, Int64(status_of(s.status)), Int64(s.iter), string("MadNLP: ", s.status),
        )
    catch e
        msg = e isa ErrorException ? e.msg : nothing
        set_failure!(result, msg isa String ? msg : "madnlp: the solver failed")
        rc = Int64(2)
    end
    flush(Core.stdout)
    return rc
end

Base.@ccallable function madnlp_solve(problem::Ptr{CNLPProblem}, nopt::Int64, keys::Ptr{Ptr{UInt8}},
                                      vals::Ptr{Ptr{UInt8}}, result::Ptr{CNLPResult})::Int64
    return c_solve(problem, nopt, keys, vals, result)
end
Base.@ccallable function cnlp_solve(problem::Ptr{CNLPProblem}, nopt::Int64, keys::Ptr{Ptr{UInt8}},
                                    vals::Ptr{Ptr{UInt8}}, result::Ptr{CNLPResult})::Int64
    return c_solve(problem, nopt, keys, vals, result)
end
Base.@ccallable madnlp_version(buf::Ptr{UInt8}, cap::Int64)::Int64 = CNLPLib.copyout(VERSION_STRING, buf, cap)
Base.@ccallable cnlp_solver_version()::Int64 = Int64(CNLPLib.CNLP_SOLVER_VERSION)
Base.@ccallable cnlp_solver_name(buf::Ptr{UInt8}, cap::Int64)::Int64 = CNLPLib.copyout("madnlp", buf, cap)

end # module
