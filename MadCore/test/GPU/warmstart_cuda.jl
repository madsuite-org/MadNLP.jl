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
