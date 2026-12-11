# A program compiled with `juliac --trim=safe` to check that MadNLP's interior-point solver
# needs no dynamic dispatch: build.sh compiles it, and the binary solves two small problems.
module MadNLPTrimDriver

using MadCore, MadNLPCore, NLPModels, LDLFactorizations

const Chain = MadNLPCore.PrecompileChainModel

# Build the options directly and pass the types they select to `build_solver` as arguments, so
# that the solver type is known at compile time. With `MadNLPSolver(nlp; options...)` it is not.
function typed_solver(nlp::NLPModels.AbstractNLPModel{T}) where {T}
    tol = T(1.0e-8)
    barrier = MadNLPCore.MonotoneUpdate(tol, T(10))
    opt = MadNLPCore.MadNLPOptions{T}(;
        tol, callback = MadCore.SparseCallback, kkt_system = MadCore.SparseKKTSystem,
        linear_solver = LDLSolver, print_level = MadCore.ERROR, barrier,
    )
    options = (
        interior_point = opt,
        linear_solver = MadCore.default_options(LDLSolver),
        iterative_refinement = MadCore.default_options(MadCore.RichardsonIterator, tol),
        logger = MadCore.MadNLPLogger(print_level = MadCore.ERROR, file_print_level = MadCore.ERROR),
        intermediate_callback = MadCore.NoUserCallback(),
    )
    return MadNLPCore.build_solver(
        nlp, options, MadCore.SparseCallback, MadCore.SparseKKTSystem, LDLSolver, MadCore.RichardsonIterator,
        MadNLPCore.InertiaAuto, MadCore.ExactHessian, MadCore.MakeParameter, MadCore.EnforceEquality;
        kkt_options = (; linear_solver_barrier = Val(false)),   # the linear solver with its own type
        barrier,
    )
end

function solve(n::Int, fixed::Bool)
    nlp = Chain(n, Float64[]; fixed)
    solver = typed_solver(nlp)
    stats = solve!(solver)
    ok = stats.status == MadCore.SOLVE_SUCCEEDED
    println(Core.stdout, string("n=", n, " fixed=", fixed, " iter=", stats.iter, " ok=", ok))
    return ok
end

function (@main)(args::Vector{String})::Cint
    n = isempty(args) ? 100 : parse(Int, args[1])
    ok = solve(n, false) & solve(n, true)
    return ok ? Cint(0) : Cint(1)
end

end
