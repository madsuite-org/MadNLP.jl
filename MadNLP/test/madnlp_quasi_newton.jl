@testset "MadNLP: $QN + $KKT" for QN in [
    MadNLP.BFGS,
    MadNLP.DampedBFGS,
], KKT in [
    MadNLP.DenseKKTSystem,
    MadNLP.DenseCondensedKKTSystem,
]
    @testset "Size: ($n, $m)" for (n, m) in [(10, 0), (10, 5), (50, 10)]
        @testset "Precision = $T" for T in (Float32, Float64)
            x0 = zeros(T, n)
            nlp = MadNLPTests.DenseDummyQP(x0; m=m)
            solver_exact = MadNLP.MadNLPSolver(
                nlp;
                print_level=MadNLP.ERROR,
                kkt_system=MadNLP.DenseKKTSystem,
                linear_solver=LapackCPUSolver,
            )
            results_ref = MadNLP.solve!(solver_exact)

            solver_qn = MadNLP.MadNLPSolver(
                nlp;
                print_level=MadNLP.ERROR,
                kkt_system=KKT,
                hessian_approximation=QN,
                linear_solver=LapackCPUSolver,
            )
            results_qn = MadNLP.solve!(solver_qn)

            @test results_qn.status == MadNLP.SOLVE_SUCCEEDED
            if T == Float64
                @test results_qn.objective ≈ results_ref.objective atol=1e-6
                @test results_qn.solution ≈ results_ref.solution atol=1e-6
                @test solver_qn.cnt.lag_hess_cnt == 0
                @test solver_exact.y ≈ solver_qn.y atol=1e-4
            end
        end
    end
end

@testset "MadNLP: LBFGS" begin
    @testset "HS15" begin
        nlp = MadNLPTests.HS15NoHessianModel()
        solver_qn = MadNLP.MadNLPSolver(
            nlp;
            callback = MadNLP.SparseCallback,
            kkt_system = MadNLP.SparseKKTSystem,
            hessian_approximation=MadNLP.CompactLBFGS,
            print_level=MadNLP.ERROR,
        )
        results_qn = MadNLP.solve!(solver_qn)
        @test results_qn.status == MadNLP.SOLVE_SUCCEEDED

    end
    @testset "init_strategy = CONSTANT" begin
        nlp = MadNLPTests.HS15NoHessianModel()
        solver_qn = MadNLP.MadNLPSolver(
            nlp;
            callback = MadNLP.SparseCallback,
            kkt_system = MadNLP.SparseKKTSystem,
            hessian_approximation = MadNLP.CompactLBFGS,
            quasi_newton_options = MadNLP.QuasiNewtonOptions(; init_strategy = MadNLP.CONSTANT, init_value = 2.0),
            print_level = MadNLP.ERROR,
        )
        results_qn = MadNLP.solve!(solver_qn)
        @test results_qn.status == MadNLP.SOLVE_SUCCEEDED

        # σₖ stays at init_value instead of following the curvature of (sₖ, yₖ)
        qn = solver_qn.kkt.quasi_newton
        Bk = zeros(2)
        @test MadNLP.MadCore.update!(qn, Bk, [1.0, 0.0], [3.0, 0.0])
        @test Bk == [2.0, 2.0]
    end
    @testset "Size: ($n, $m)" for (n, m) in [(10, 0), (10, 5), (50, 10)]
        @testset "Precision = $T" for T in (Float32, Float64, Float128)
            x0 = zeros(T, n)
            nlp = MadNLPTests.DenseDummyQP(x0; m=m)
            # Reference solve with exact Hessian
            solver_exact = MadNLP.MadNLPSolver(
                nlp;
                linear_solver = (T == Float128) ? MadNLP.LDLSolver : MadNLP.MumpsSolver,
                callback = MadNLP.SparseCallback,
                kkt_system = MadNLP.SparseKKTSystem,
                print_level=MadNLP.ERROR,
            )
            results_ref = MadNLP.solve!(solver_exact)

            # LBFGS solve
            solver_qn = MadNLP.MadNLPSolver(
                nlp;
                linear_solver = (T == Float128) ? MadNLP.LDLSolver : MadNLP.MumpsSolver,
                callback = MadNLP.SparseCallback,
                kkt_system = MadNLP.SparseKKTSystem,
                hessian_approximation=MadNLP.CompactLBFGS,
                print_level=MadNLP.ERROR,
            )
            results_qn = MadNLP.solve!(solver_qn)

            @test results_qn.status == MadNLP.SOLVE_SUCCEEDED || results_qn.status == MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL
            if T == Float64
                @test results_qn.objective ≈ results_ref.objective atol=1e-6
                @test results_qn.solution ≈ results_ref.solution atol=1e-6
                @test solver_qn.cnt.lag_hess_cnt == 0
                @test solver_exact.y ≈ solver_qn.y atol=1e-4
            end

            # Test accuracy of KKT solver with LBFGS
            b, x, w = solver_qn.p, solver_qn.d, solver_qn._w4
            fill!(b.values, one(T))
            MadNLP.solve_refine_wrapper!(x, solver_qn, b, w)
            mul!(w, solver_qn.kkt, x)
            if T == Float64
                @test norm(w.values .- b.values, Inf) <= 1e-6
            end
        end
    end
end

# The quasi-Newton approximations live in the block of the variables, which eliminating the slacks
# does not touch: the iterates are those of the system with slacks. (Dense BFGS under MakeParameter
# does not converge on this problem, with or without the slacks.)
@testset "MadNLP: $QN, slacks eliminated, $fixed + $equality" for (QN, K, callback, linear_solver, fixed, equality) in [
        (MadNLP.CompactLBFGS, MadNLP.SparseKKTSystem, MadNLP.SparseCallback, MadNLP.MumpsSolver, MadNLP.MakeParameter, MadNLP.EnforceEquality),
        (MadNLP.CompactLBFGS, MadNLP.SparseKKTSystem, MadNLP.SparseCallback, MadNLP.MumpsSolver, MadNLP.HoldFixed, MadNLP.EnforceEquality),
        (MadNLP.CompactLBFGS, MadNLP.SparseKKTSystem, MadNLP.SparseCallback, MadNLP.MumpsSolver, MadNLP.HoldFixed, MadNLP.HoldEquality),
        (MadNLP.BFGS, MadNLP.DenseKKTSystem, MadNLP.DenseCallback, LapackCPUSolver, MadNLP.HoldFixed, MadNLP.EnforceEquality),
        (MadNLP.BFGS, MadNLP.DenseKKTSystem, MadNLP.DenseCallback, LapackCPUSolver, MadNLP.HoldFixed, MadNLP.HoldEquality),
        (MadNLP.DampedBFGS, MadNLP.DenseKKTSystem, MadNLP.DenseCallback, LapackCPUSolver, MadNLP.HoldFixed, MadNLP.EnforceEquality),
        (MadNLP.DampedBFGS, MadNLP.DenseKKTSystem, MadNLP.DenseCallback, LapackCPUSolver, MadNLP.HoldFixed, MadNLP.HoldEquality),
    ]
    nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5, fixed_variables = [2], equality_cons = [1, 3])
    opts = (; callback, linear_solver, hessian_approximation = QN, fixed_variable_treatment = fixed, print_level = MadNLP.ERROR)
    eliminated = MadNLP.MadNLPSolver(nlp; opts..., kkt_system = MadNLP.SlackEliminatedKKTSystem{K}, equality_treatment = equality)
    result = MadNLP.solve!(eliminated)
    @test result.status == MadNLP.SOLVE_SUCCEEDED
    @test eliminated.cnt.lag_hess_cnt == 0
    # the dense system holds no slacks: its reference enforces the equalities
    plain_equality = K <: MadNLP.DenseKKTSystem && equality == MadNLP.HoldEquality ? MadNLP.EnforceEquality : equality
    reference = MadNLP.solve!(MadNLP.MadNLPSolver(nlp; opts..., kkt_system = K, equality_treatment = plain_equality))
    # the same iterations, counted at a tolerance far above round-off: near 1e-8, the objective changes
    # by less than its rounding error, which then decides the step length
    iterations(kkt_system, equality_treatment) =
        MadNLP.solve!(MadNLP.MadNLPSolver(nlp; opts..., kkt_system, equality_treatment, tol = 1.0e-4)).iter
    if plain_equality == equality
        @test iterations(MadNLP.SlackEliminatedKKTSystem{K}, equality) == iterations(K, equality)
    end
    @test result.solution ≈ reference.solution atol = 1.0e-6
    @test result.multipliers ≈ reference.multipliers atol = 1.0e-5
end
