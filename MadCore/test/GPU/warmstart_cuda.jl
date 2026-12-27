import SparseArrays

# reset! with cuDSS, on the device. `CyclicQPGPU` is defined in condensed_mul_cuda.jl.
@testset "MadNLP -- reset!(::CUDSSState): full factorization, reanalyze" begin
    # after reset!, the next factorization is a full one, not a refactorization
    CUDSSState = Base.get_extension(MadCore, :MadCoreCUDSSExt).CUDSSState
    A = SparseArrays.SparseMatrixCSC{Float64, Cint}(SparseArrays.sparse([4.0 0.0 0.0; 1.0 3.0 0.0; 0.0 1.0 2.0]))
    M = CUDSSState(CUDA.CUSPARSE.CuSparseMatrixCSC(A))
    MadCore.factorize!(M)
    @test !M.inner.fresh_factorization
    M.improved = true; M.reanalysis_cnt = 2     # as left by improve! in an earlier solve
    @test MadCore.reset!(M) === M
    @test M.inner.fresh_factorization
    @test !M.improved && M.reanalysis_cnt == 0
    # with reanalyze, the next factorization also redoes the analysis
    @test M.analyzed
    @test MadCore.reset!(M; reanalyze = true) === M
    @test !M.analyzed
    MadCore.factorize!(M)
    @test M.analyzed
end

@testset "MadNLP -- reset!(solver) with cuDSS: a reset solver repeats the solve" begin
    # Bit for bit with the augmented system and `cudss_deterministic = true`. Otherwise, and with the
    # condensed system (cuSPARSE's CSC products are not deterministic), the solves agree to a tolerance.
    n = 40
    for (kkt, det) in ((MadNLP.SparseKKTSystem, true), (MadNLP.SparseKKTSystem, false), (MadNLP.SparseCondensedKKTSystem, false))
        opts = (
            print_level = MadNLP.ERROR, tol = 1.0e-8, kkt_system = kkt, linear_solver = MadNLP.CUDSSSolver,
            cudss_deterministic = det,
        )
        newsolver() = MadNLPSolver(CyclicQPGPU(CUDA.zeros(Float64, n)); opts...)
        same(a, b) = det ? Array(a) == Array(b) : isapprox(Array(a), Array(b); rtol = 1.0e-6)
        fresh = MadNLP.solve!(newsolver())
        @test fresh.status == MadNLP.SOLVE_SUCCEEDED
        solver = newsolver()
        MadNLP.solve!(solver)
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test (det ? again.iter == fresh.iter : abs(again.iter - fresh.iter) <= max(2, fresh.iter ÷ 5))
        @test same(again.solution, fresh.solution) && same(again.multipliers, fresh.multipliers)
    end
end

@testset "MadNLP -- HoldFixed and HoldEquality with cuDSS: solves, and reset! as the bounds change" begin
    # x₃ and x₉ fixed, rows 1 and 3 equalities; then x₃ freed, x₁ fixed, row 1 a range and row 2 an
    # equality. Index sets refilled on the device; `cudss_deterministic = true` throughout.
    qp() = MadNLPTests.DenseDummyQP(zeros(10); m = 4, fixed_variables = [3, 9], equality_cons = [1, 3])
    change!(nlp) = (nlp.meta.lvar[3] = 0.0; nlp.meta.lvar[1] = nlp.meta.uvar[1] = 0.5; nlp.meta.ucon[1] = 1.0; nlp.meta.ucon[2] = 0.0)
    held = (; fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality)
    cpu_opts = (; print_level = MadNLP.ERROR, callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem, held...)
    gpu_opts = (;
        print_level = MadNLP.ERROR, kkt_system = MadNLP.SparseKKTSystem, linear_solver = MadNLP.CUDSSSolver,
        cudss_deterministic = true, held...,
    )
    for presolve! in (identity, change!)
        nlp = qp()
        presolve!(nlp)
        cpu = madnlp(nlp; cpu_opts...)
        gpu = madnlp(MadNLP.SparseWrapperModel(CuVector, nlp); gpu_opts...)
        @test cpu.status == gpu.status == MadNLP.SOLVE_SUCCEEDED
        @test isapprox(Array(gpu.solution), cpu.solution; atol = 1.0e-6)
        @test Array(gpu.solution)[presolve! === identity ? [3, 9] : [1, 9]] == nlp.meta.lvar[presolve! === identity ? [3, 9] : [1, 9]]
    end
    # The analysis kept by `reset!` was computed from the matrix before the change, so the solve
    # matches a fresh one bit for bit only when `reset!` redoes it
    changed = qp()
    change!(changed)
    fresh = madnlp(MadNLP.SparseWrapperModel(CuVector, changed); gpu_opts...)
    for reanalyze in (false, true)
        nlp = qp()
        solver = MadNLPSolver(MadNLP.SparseWrapperModel(CuVector, nlp); gpu_opts...)
        MadNLP.solve!(solver)
        change!(nlp)
        again = MadNLP.solve!(MadNLP.reset!(solver; reanalyze))
        cb = MadNLP.get_cb(solver)
        @test Array(cb.ind_fixed) == [1, 9] && findall(iszero, Array(MadNLP._keep_slacks(cb))) == [2, 3]
        @test again.status == fresh.status == MadNLP.SOLVE_SUCCEEDED && again.iter == fresh.iter
        same(a, b) = reanalyze ? Array(a) == Array(b) : isapprox(Array(a), Array(b); atol = 1.0e-12)
        @test same(again.solution, fresh.solution) && same(again.multipliers, fresh.multipliers)
        @test same(again.multipliers_L, fresh.multipliers_L) && same(again.multipliers_U, fresh.multipliers_U)
    end
    # reset! refills the index sets on the device as on the CPU, without allocating there
    nlp, cpu_nlp = qp(), qp()
    solver = MadNLPSolver(MadNLP.SparseWrapperModel(CuVector, nlp); gpu_opts...)
    cpu_solver = MadNLPSolver(cpu_nlp; cpu_opts...)
    cb, cpu_cb = MadNLP.get_cb(solver), MadNLP.get_cb(cpu_solver)
    MadNLP._update_bounds!(cb)
    change!(nlp)
    change!(cpu_nlp)
    MadCore._copy_meta!(cb.nlp)
    @test CUDA.@allocated(MadNLP._update_bounds!(cb)) == 0
    MadNLP._update_bounds!(cpu_cb)
    for f in (:ind_fixed, :ind_lb, :ind_ub, :keep)
        @test Array(getfield(cb, f)) == getfield(cpu_cb, f)
    end
    # masks of many chunks of the kernel's workgroup, and one of them a lazy broadcast over a view
    lazy(f, args...) = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
    for len in (255, 256, 257, 3000), p in (0.0, 0.3, 1.0)
        a, b = rand(len) .< p, rand(len ÷ 2) .< p
        cpu = MadCore.refill_active!(MadCore.empty_active(zeros(Int, 1), count(a) + count(b) + 3), a, b)
        ind = MadCore.empty_active(CuVector{Int}(undef, 1), count(a) + count(b) + 3)
        bv = CuVector(Float64.(b))
        MadCore.refill_active!(ind, CuVector(a), lazy(>, view(bv, CuVector(1:length(b))), 0.5))
        @test Array(collect(ind)) == collect(cpu)
        count(a) + count(b) > 1 && @test_throws ArgumentError MadCore.refill_active!(
            MadCore.empty_active(CuVector{Int}(undef, 1), count(a) + count(b) - 1), CuVector(a), CuVector(b),
        )
    end
end
