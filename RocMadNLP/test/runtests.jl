using Test, RocMadNLP, MadNLPCore, MadCore, AMDGPU

include(joinpath(pkgdir(MadNLPCore), "test", "gpu_frontend_suite.jl"))
using .GPUFrontendSuite

@testset "RocMadNLP" begin
    @testset "$T" for T in test_precisions((Float64,))
        test_gpu_frontend(
            RocMadNLP, ROCVector; T, backend = AMDGPU.ROCBackend, solvers = (SDSSolver, LapackROCmSolver),
            sparse_solver = SDSSolver, functional = AMDGPU.functional(), check_linear_options = check_sds_options(T),
        )
        AMDGPU.functional() && test_sds_factorizations(ROCVector; T)
    end
end
