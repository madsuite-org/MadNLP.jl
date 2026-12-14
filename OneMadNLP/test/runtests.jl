using Test, OneMadNLP, MadNLPCore, MadCore, oneAPI

include(joinpath(pkgdir(MadNLPCore), "test", "gpu_frontend_suite.jl"))
using .GPUFrontendSuite

# Arc GPUs have no native Float64: by default the solves run in Float32 there.
const DEFAULT_T = oneAPI.functional() && oneL0.module_properties(oneAPI.device()).fp64flags == 0 ? Float32 : Float64

@testset "OneMadNLP" begin
    @testset "$T" for T in test_precisions((DEFAULT_T,))
        test_gpu_frontend(
            OneMadNLP, oneVector; T, backend = oneAPI.oneAPIBackend, solvers = (SDSSolver, LapackOneMKLSolver),
            sparse_solver = SDSSolver, functional = oneAPI.functional(), check_linear_options = check_sds_options(T),
        )
        oneAPI.functional() || continue
        test_sds_factorizations(oneVector; T)
        @testset "HS15 under CondensedPreset" begin
            nlp = MadCore.SparseWrapperModel(oneVector, MadNLPCore.HS15Model(; T))
            stats = madnlp(nlp; preset = MadNLPCore.CondensedPreset, print_level = MadNLPCore.ERROR)
            @test stats.status == MadNLPCore.SOLVE_SUCCEEDED
            # The minimum the equality-condensed scheme reaches from the origin, up to the precision of
            # T and the relaxed bounds of the condensed KKT system.
            @test stats.objective ≈ T(306.5) rtol = 1.0e-2
            @test Array(stats.solution) ≈ T[0.5, 2.0] rtol = 1.0e-2
        end
    end
    if oneAPI.functional()
        @testset "oneMKL Cholesky reports failure" begin
            for (A, expected) in (
                    (Float32[2 0; 0 3], (2, 0, 0)),
                    (Float32[1 0; 0 -1], (0, 2, 0)),
                )
                opt = MadCore.LapackOptions(MadCore.CHOLESKY)
                M = MadCore.create_linear_solver(LapackOneMKLSolver, oneArray(A); opt)
                MadCore.factorize!(M)
                @test MadCore.inertia(M) == expected
            end
        end
    end
end
