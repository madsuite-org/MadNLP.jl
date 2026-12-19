using Test, MtlMadNLP, MadNLPCore, MadCore, Metal

include(joinpath(pkgdir(MadNLPCore), "test", "gpu_frontend_suite.jl"))
using .GPUFrontendSuite

# Metal has no Float64.
@testset "MtlMadNLP" begin
    @testset "$T" for T in test_precisions((Float32,))
        test_gpu_frontend(
            MtlMadNLP, MtlVector; T, backend = Metal.MetalBackend, solvers = (SDSSolver,),
            sparse_solver = SDSSolver, functional = Metal.functional(), check_linear_options = check_sds_options(T),
        )
        Metal.functional() || continue
        test_sds_factorizations(MtlVector; T)
        @testset "HS15 under CondensedPreset" begin
            nlp = MadCore.SparseWrapperModel(MtlVector, MadNLPCore.HS15Model(; T))
            stats = madnlp(nlp; preset = MadNLPCore.CondensedPreset, print_level = MadNLPCore.ERROR)
            @test stats.status == MadNLPCore.SOLVE_SUCCEEDED
            # The minimum the equality-condensed scheme reaches from the origin, up to the precision of
            # T and the relaxed bounds of the condensed KKT system.
            @test stats.objective ≈ T(306.5) rtol = 1.0e-2
            @test Array(stats.solution) ≈ T[0.5, 2.0] rtol = 1.0e-2
        end
    end
end
