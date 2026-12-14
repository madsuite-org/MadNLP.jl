using Test, CuMadNLP, MadNLPCore, MadCore, CUDA

include(joinpath(pkgdir(MadNLPCore), "test", "gpu_frontend_suite.jl"))
using .GPUFrontendSuite

# cuDSS does not support element types such as Float32x2: SDSSolver handles them once SparseDirectSolver
# (Julia 1.13) is loaded, which CuMadNLP itself does not do
any(T -> !(T <: Union{Float32, Float64}), test_precisions((Float64,))) && @eval import SparseDirectSolver

# cuDSS's options on HS15 under each preset, for models with elements of type T
check_cudss_options(::Type{T}) where {T} = function (preset, lopt)
    if preset === MadNLPCore.ShiftedPreset
        @test lopt.cudss_algorithm == MadCore.LDL
        @test lopt.cudss_pivot_epsilon == convert(Float64, MadNLPCore.preset_perturbation(T))
        @test lopt.cudss_matching && lopt.cudss_deferred_analysis
    elseif preset === MadNLPCore.CondensedPreset
        # Cholesky without pivoting or matching
        @test lopt.cudss_algorithm == MadCore.CHOLESKY && lopt.cudss_pivot_epsilon == 0.0
        @test !lopt.cudss_pivoting && !lopt.cudss_matching && lopt.cudss_deferred_analysis
    elseif preset === MadNLPCore.AugmentedPreset
        @test lopt.cudss_pivot_type == 'B' && lopt.cudss_matching && lopt.cudss_reanalyze_on_improve
        @test !lopt.cudss_refactorization
    end
    return nothing
end

@testset "CuMadNLP" begin
    @testset "$T" for T in test_precisions((Float64,))
        # cuDSS for the element types it supports, SparseDirectSolver.jl for others (Float32x2)
        cudss = T <: Union{Float32, Float64}
        test_gpu_frontend(
            CuMadNLP, CuVector; T, backend = CUDA.CUDABackend, solvers = (CUDSSSolver, SDSSolver, LapackCUDASolver),
            sparse_solver = cudss ? CUDSSSolver : SDSSolver, functional = CUDA.functional(),
            check_linear_options = cudss ? check_cudss_options(T) : check_sds_options(T),
        )
    end
    @testset "MadNLPCoreCUDAExt sets the options of cuDSS" begin
        CUDAExt = Base.get_extension(MadNLPCore, :MadNLPCoreCUDAExt)
        @test CUDAExt !== nothing
        M = MadNLPCore.AbstractNLPModel{Float64, CuVector{Float64}}
        @test which(
            MadCore.default_options,
            Tuple{M, Type{MadNLPCore.ShiftedPreset}, Type{MadNLPCore.SparseKKTSystem}, Type{CUDSSSolver}},
        ).module === CUDAExt
    end
end
