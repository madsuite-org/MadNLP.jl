using Test
using NLPModels
using LinearAlgebra
using MadNLPTests
using SparseArrays
using Random

function _compare_dense_with_sparse(
    kkt_system, n, m, ind_fixed, ind_eq;
    inertia=MadNLP.InertiaBased,
)

    for (T, tol, atol) in [(Float32, Float32(1.0e-4), Float32(1.0e-3)), (Float64, 1.0e-8, 1.0e-6)]

        sparse_options = Dict{Symbol, Any}(
            :kkt_system=>MadNLP.SparseKKTSystem,
            :callback=>MadNLP.SparseCallback,
            :inertia_correction_method=>inertia,
            :linear_solver=>MadNLP.LapackCPUSolver,
            :print_level=>MadNLP.ERROR,
            :dual_initialized=>true,
            :tol=>tol
        )
        dense_options = Dict{Symbol, Any}(
            :kkt_system=>kkt_system,
            :callback=>MadNLP.DenseCallback,
            :inertia_correction_method=>inertia,
            :linear_solver=>MadNLP.LapackCPUSolver,
            :print_level=>MadNLP.ERROR,
            :dual_initialized=>true,
            :tol=>tol
        )

        # N.B.: depending on the variables we fix, the problem may not satisfy
        # LICQ, implying the multipliers are non-unique at the solution.
        nlp = MadNLPTests.DenseDummyQP(zeros(T,n), m=m, fixed_variables=ind_fixed, equality_cons=ind_eq)

        solver = MadNLPSolver(nlp; sparse_options...)
        solverd = MadNLPSolver(nlp; dense_options...)

        result_sparse = MadNLP.solve!(solver)
        result_dense = MadNLP.solve!(solverd)

        # Check that dense formulation matches exactly sparse formulation
        @test result_dense.status == MadNLP.SOLVE_SUCCEEDED
        @test result_sparse.counters.k == result_dense.counters.k
        @test result_sparse.objective ≈ result_dense.objective atol=atol
        @test result_sparse.solution ≈ result_dense.solution atol=atol
        ind_free = setdiff(1:n, ind_fixed)
        n_free = length(ind_free)
        @test solver.kkt.jac_com[:, 1:n_free] == solverd.kkt.jac[:, ind_free]
    end
end

@testset "MadNLP: API $(kkt)" for kkt in [
    MadNLP.DenseKKTSystem,
    MadNLP.DenseCondensedKKTSystem,
    ]

    n = 10 # number of variables
    @testset "Unconstrained" begin
        dense_options = Dict{Symbol, Any}(
            :kkt_system=>kkt,
            :linear_solver=>MadNLP.LapackCPUSolver,
        )
        m = 0
        nlp = MadNLPTests.DenseDummyQP(zeros(n); m=m)
        solverd = MadNLPSolver(nlp; dense_options...)

        kkt = solverd.kkt
        @test isempty(kkt.jac)
        @test solverd.kkt.linear_solver.A === kkt.aug_com
        @test size(kkt.hess) == (n, n)
        @test length(kkt.pr_diag) == n
        @test length(kkt.du_diag) == m

        # Test that using a sparse solver is forbidden in dense mode
        dense_options_error = Dict{Symbol, Any}(
            :kkt_system=>kkt,
            :linear_solver=>MadNLP.UmfpackSolver,
        )
        @test_throws Exception MadNLPSolver(nlp; dense_options_error...)
    end
    @testset "Constrained" begin
        dense_options = Dict{Symbol, Any}(
            :kkt_system=>MadNLP.DenseKKTSystem,
            :linear_solver=>MadNLP.LapackCPUSolver,
        )
        m = 5
        nlp = MadNLPTests.DenseDummyQP(zeros(n); m=m)
        solverd = MadNLPSolver(nlp; dense_options...)
        ns = length(solverd.ind_ineq)

        kkt = solverd.kkt
        @test isa(kkt, MadNLP.DenseKKTSystem)
        @test size(kkt.jac) == (m, n)
        @test solverd.kkt.linear_solver.A === kkt.aug_com
        @test size(kkt.hess) == (n, n)
        @test length(kkt.pr_diag) == n + ns
        @test length(kkt.du_diag) == m
    end
end


@testset "MadNLP: option kkt_system=$(kkt)" for kkt in [MadNLP.DenseKKTSystem, MadNLP.DenseCondensedKKTSystem]
    @testset "Size: ($n, $m)" for (n, m) in [(10, 0), (10, 5), (50, 10)]
        _compare_dense_with_sparse(kkt, n, m, Int[], Int[])
        _compare_dense_with_sparse(kkt, n, m, Int[], Int[]; inertia=MadNLP.InertiaFree)
    end
    # Test with non-trivial equality constraints.
    @testset "Equality constraints" begin
        n, m = 20, 15
        _compare_dense_with_sparse(kkt, n, m, Int[], Int[1, 8])
        _compare_dense_with_sparse(kkt, n, m, Int[], Int[1, 8]; inertia=MadNLP.InertiaFree)
    end
    @testset "Fixed variables" begin
        n, m = 10, 5
        _compare_dense_with_sparse(kkt, n, m, Int[1, 2], Int[])
        _compare_dense_with_sparse(kkt, n, m, Int[1, 2], Int[]; inertia = MadNLP.InertiaFree)
    end
    # Under MakeParameter the dense callback keeps the fixed variables, but scales the problem as the
    # sparse callback, which removes them, does.
    @testset "Fixed variables: scaling" begin
        nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5, fixed_variables = [1, 2])
        options = (; print_level = MadNLP.ERROR, linear_solver = MadNLP.LapackCPUSolver)
        sparse = MadNLPSolver(nlp; options..., kkt_system = MadNLP.SparseKKTSystem, callback = MadNLP.SparseCallback)
        dense = MadNLPSolver(nlp; options..., kkt_system = kkt, callback = MadNLP.DenseCallback)
        MadNLP.initialize!(sparse)
        MadNLP.initialize!(dense)
        # at the initial point, the fixed variables' derivatives would set the objective's scale
        g = zeros(10)
        NLPModels.grad!(nlp, MadNLP.variable(MadNLP.get_x(dense)), g)
        @test maximum(abs, g[1:2]) > 100 > maximum(abs, g[3:end])
        @test MadNLP.get_cb(dense).obj_scale[] == MadNLP.get_cb(sparse).obj_scale[] == 1
        @test MadNLP.get_cb(dense).con_scale ≈ MadNLP.get_cb(sparse).con_scale
    end
    # Under MakeParameter the fixed variables lose their bounds, but the slacks of relaxed
    # equalities keep theirs.
    @testset "Fixed variables and relaxed equalities" begin
        nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5, fixed_variables = [1, 2], equality_cons = [1, 3])
        options = (; print_level = MadNLP.ERROR, equality_treatment = MadNLP.RelaxEquality, linear_solver = MadNLP.LapackCPUSolver)
        sparse = MadNLPSolver(nlp; options..., kkt_system = MadNLP.SparseKKTSystem, callback = MadNLP.SparseCallback)
        dense = MadNLPSolver(nlp; options..., kkt_system = kkt, callback = MadNLP.DenseCallback)
        # the same bounded components: a dense index (the variables, then the slacks) mapped to the sparse
        # one (the free variables, then the slacks)
        free = findall(NLPModels.get_lvar(nlp) .< NLPModels.get_uvar(nlp))
        n = NLPModels.get_nvar(nlp)
        to_sparse(i) = i <= n ? findfirst(==(i), free) : i - n + length(free)
        @test to_sparse.(MadNLP.get_cb(dense).ind_lb) == MadNLP.get_cb(sparse).ind_lb
        @test to_sparse.(MadNLP.get_cb(dense).ind_ub) == MadNLP.get_cb(sparse).ind_ub
        result_sparse, result_dense = MadNLP.solve!(sparse), MadNLP.solve!(dense)
        @test result_dense.status == MadNLP.SOLVE_SUCCEEDED
        @test result_dense.objective ≈ result_sparse.objective rtol = 1.0e-6
        @test result_dense.solution ≈ result_sparse.solution atol = 1.0e-6
    end
end

# min x₁² + x₂²  s.t.  1e4 x₁x₂ = 1e4,  x₁ + x₂² + x₃ ≤ 10,  x₃ = 1: the constraints are nonlinear and
# the gradient-based scaling scales the first one.
struct ScaledNonlinearModel <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
function ScaledNonlinearModel(; fixed)
    l3, u3 = fixed ? (1.0, 1.0) : (0.0, 2.0)
    return ScaledNonlinearModel(
        NLPModels.NLPModelMeta(
            3; ncon = 2, nnzj = 5, nnzh = 4, x0 = [3.0, 0.5, 1.0], lvar = [-Inf, -Inf, l3], uvar = [Inf, Inf, u3],
            lcon = [1.0e4, -Inf], ucon = [1.0e4, 10.0], minimize = true,
        ),
        NLPModels.Counters(),
    )
end
_jac(x) = [1.0e4 * x[2] 1.0e4 * x[1] 0.0; 1.0 2 * x[2] 1.0]
NLPModels.obj(::ScaledNonlinearModel, x::AbstractVector) = x[1]^2 + x[2]^2 + (x[3] - 1)^2
NLPModels.grad!(::ScaledNonlinearModel, x::AbstractVector, g::AbstractVector) = (g .= [2 * x[1], 2 * x[2], 2 * (x[3] - 1)]; g)
NLPModels.cons!(::ScaledNonlinearModel, x::AbstractVector, c::AbstractVector) = (c .= [1.0e4 * x[1] * x[2], x[1] + x[2]^2 + x[3]]; c)
NLPModels.jac_structure!(::ScaledNonlinearModel, I::AbstractVector, J::AbstractVector) = (I .= [1, 1, 2, 2, 2]; J .= [1, 2, 1, 2, 3]; (I, J))
NLPModels.jac_coord!(::ScaledNonlinearModel, x::AbstractVector, v::AbstractVector) = (v .= [1.0e4 * x[2], 1.0e4 * x[1], 1.0, 2 * x[2], 1.0]; v)
NLPModels.jac_dense!(::ScaledNonlinearModel, x::AbstractVector, J::AbstractMatrix) = (J .= _jac(x); J)
NLPModels.jtprod!(::ScaledNonlinearModel, x::AbstractVector, v::AbstractVector, w::AbstractVector) = (w .= _jac(x)' * v; w)
NLPModels.hess_structure!(::ScaledNonlinearModel, I::AbstractVector, J::AbstractVector) = (I .= [1, 2, 2, 3]; J .= [1, 1, 2, 3]; (I, J))
function NLPModels.hess_coord!(::ScaledNonlinearModel, x::AbstractVector, y::AbstractVector, v::AbstractVector; obj_weight = 1.0)
    return v .= [2 * obj_weight, 1.0e4 * y[1], 2 * obj_weight + 2 * y[2], 2 * obj_weight]
end
function NLPModels.hess_dense!(::ScaledNonlinearModel, x::AbstractVector, y::AbstractVector, H::AbstractMatrix; obj_weight = 1.0)
    w, a = 2 * obj_weight, 1.0e4 * y[1]
    return H .= [w a 0.0; a w + 2 * y[2] 0.0; 0.0 0.0 w]
end

@testset "Dense callback: constraint scaling in the Hessian (fixed = $fixed)" for fixed in (false, true)
    nlp = ScaledNonlinearModel(; fixed)
    options = (; print_level = MadNLP.ERROR, linear_solver = MadNLP.LapackCPUSolver)
    sparse = MadNLPSolver(nlp; options..., kkt_system = MadNLP.SparseKKTSystem, callback = MadNLP.SparseCallback)
    dense = MadNLPSolver(nlp; options..., kkt_system = MadNLP.DenseKKTSystem, callback = MadNLP.DenseCallback)
    MadNLP.initialize!(sparse)
    MadNLP.initialize!(dense)
    @test MadNLP.get_cb(dense).con_scale[1] < 1

    # the two callbacks give the same Hessian on the free variables
    x, y = [1.5, -0.7, 1.0], [1.3, -0.4]
    free = fixed ? (1:2) : (1:3)
    Hs, Hd = zeros(length(free), length(free)), zeros(3, 3)
    MadNLP.eval_lag_hess_callback!(MadNLP.get_cb(sparse), x[free], y, Hs)
    MadNLP.eval_lag_hess_callback!(MadNLP.get_cb(dense), x, y, Hd)
    @test Hd[free, free] ≈ Hs

    for kkt in (MadNLP.DenseKKTSystem, MadNLP.DenseCondensedKKTSystem)
        ref = madnlp(nlp; options..., kkt_system = MadNLP.SparseKKTSystem, callback = MadNLP.SparseCallback)
        sol = madnlp(nlp; options..., kkt_system = kkt, callback = MadNLP.DenseCallback)
        @test sol.status == ref.status == MadNLP.SOLVE_SUCCEEDED
        @test sol.iter <= ref.iter + 2
        @test sol.solution ≈ ref.solution atol = 1.0e-6
    end
end

@testset "Fixed variables: points of equal norm" begin
    # the callback must not take a point for the last one because their norms are equal
    nlp = ScaledNonlinearModel(; fixed = true)
    cb = MadNLP.create_callback(MadNLP.SparseCallback, nlp)
    c = zeros(2)
    for x in ([3.0, 4.0], [4.0, 3.0], [-4.0, 3.0])
        @test MadNLP.eval_f_callback(cb, x) == NLPModels.obj(nlp, [x; 1.0])
        @test MadNLP.eval_cons_callback!(cb, x, c) == [1.0e4 * x[1] * x[2], x[1] + x[2]^2 + 1.0]
    end
end

# Now we do not support custom KKT constructor
# @testset "MadNLP: custom KKT constructor" begin
#     solver = MadNLPSolver(nlp; kkt_system = MadNLP.DenseKKTSystem, linear_solver=LapackCPUSolver)
#     @test isa(solver.kkt, KKT)
# end

@testset "MadNLP: restart (PR #113)" begin
    n, m = 10, 6
    nlp = MadNLPTests.DenseDummyQP(zeros(n); m=m)
    sparse_options = Dict{Symbol, Any}(
        :kkt_system=>MadNLP.SparseKKTSystem,
        :callback=>MadNLP.SparseCallback,
        :print_level=>MadNLP.ERROR,
    )

    solver = MadNLPSolver(nlp; sparse_options...)
    MadNLP.solve!(solver)

    # Restart (should hit MadNLP.reinitialize function)
    res = MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "MadNLP: least-squares multipliers, $(kkt)" for kkt in [MadNLP.DenseKKTSystem, MadNLP.DenseCondensedKKTSystem]
    function ls_multipliers(solver)
        MadNLP.set_initial_rhs!(solver, MadNLP.get_kkt(solver))
        MadNLP.initialize!(MadNLP.get_kkt(solver))
        MadNLP.factorize_wrapper!(solver)
        solved = MadNLP.solve_refine_wrapper!(MadNLP.get_d(solver), solver, MadNLP.get_p(solver), MadNLP.get__w4(solver))
        return solved, MadNLP.dual(MadNLP.get_d(solver))
    end
    nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5)
    options = (; print_level = MadNLP.ERROR, linear_solver = MadNLP.LapackCPUSolver)
    dense = MadNLPSolver(nlp; options..., kkt_system = kkt, callback = MadNLP.DenseCallback)
    sparse = MadNLPSolver(nlp; options..., kkt_system = MadNLP.SparseKKTSystem, callback = MadNLP.SparseCallback)
    MadNLP.solve!(dense)
    MadNLP.solve!(sparse)
    # at the solution, where active bounds make the bound diagonals large
    dense_solved, dense_y = ls_multipliers(dense)
    sparse_solved, sparse_y = ls_multipliers(sparse)
    @test dense_solved && sparse_solved
    @test dense_y ≈ sparse_y rtol = 1.0e-10
end
