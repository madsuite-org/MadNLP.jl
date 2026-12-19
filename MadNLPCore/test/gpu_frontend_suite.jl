# Tests shared by the GPU entry points (CuMadNLP, RocMadNLP, MtlMadNLP, OneMadNLP). Each entry
# point includes this file from its own tests:
#
#     include(joinpath(pkgdir(MadNLPCore), "test", "gpu_frontend_suite.jl"))
#     GPUFrontendSuite.test_gpu_frontend(RocMadNLP, ROCVector; backend = ROCBackend, ...)
#
# and adds the tests of what only it has (cuDSS, oneMKL, the Float32 paths of Metal).

module GPUFrontendSuite

using Test, LinearAlgebra, SparseArrays
import MadCore, MadNLPCore
# Float32x2 and GPUDouble32, double-single types that emulate double precision with two Float32
import MultiFloats
include(joinpath(@__DIR__, "doublefloats_shim.jl"))   # until DoubleFloats releases its Float64 conversion

export test_gpu_frontend, check_sds_options, test_sds_factorizations, test_precisions, parse_precision

"""
    test_precisions(default)

The element types to run the GPU tests in: those listed in the environment variable
`MADNLP_TEST_PRECISION`, separated by commas (`Float32`, `Float64`, and the double-single types
`Float32x2` of MultiFloats.jl and `GPUDouble32` of DoubleFloats.jl, which emulate double precision
with two `Float32`), or
`default` (a tuple of types) when it is unset. CI sets it per runner, as a GPU without native
`Float64` (Intel Arc, Apple) runs `Float32` and `Float32x2` only.
"""
function test_precisions(default)
    s = strip(get(ENV, "MADNLP_TEST_PRECISION", ""))
    isempty(s) && return Tuple(default)
    return Tuple(map(parse_precision, strip.(split(s, ","))))
end

const PRECISIONS = Dict(
    "Float32" => Float32, "Float64" => Float64,
    "Float32x2" => MultiFloats.Float32x2, "GPUDouble32" => DoubleFloats.GPUDouble32,
)

parse_precision(name) = get(PRECISIONS, name) do
    error("MADNLP_TEST_PRECISION: unknown precision $name (expected one of $(join(sort!(collect(keys(PRECISIONS))), ", ")))")
end

"""
    test_gpu_frontend(pkg, VT; backend, solvers, sparse_solver, functional, T = Float64,
                      check_linear_options = (preset, lopt) -> nothing)

Test the GPU entry point `pkg` for models on the vector type `VT` (`CuVector`, `ROCVector`, ...)
with elements of type `T`. `backend` is the KernelAbstractions backend `pkg` exports, `solvers`
the linear solvers it exports and `sparse_solver` its default sparse solver.
`check_linear_options(preset, lopt)` tests the options of `sparse_solver` that `preset`
(`MadNLPCore.ShiftedPreset`, `CondensedPreset` or `AugmentedPreset`) sets on HS15.

The tests that need a GPU run only when `functional` is true.
"""
function test_gpu_frontend(
        pkg::Module, VT::Type;
        backend, solvers, sparse_solver, functional::Bool, T::Type = Float64,
        check_linear_options = (preset, lopt) -> nothing,
    )
    @testset "Exports and extensions" begin
        @test pkg.madnlp === MadNLPCore.madnlp
        @test Base.isexported(pkg, :madnlp)
        @test Base.isexported(pkg, nameof(backend))
        @test getfield(pkg, nameof(backend)) === backend
        @test sparse_solver in solvers
        for S in solvers
            @test Base.isexported(pkg, nameof(S))
            @test getfield(pkg, nameof(S)) === S
            @test getfield(MadCore, nameof(S)) === S
            # the extension of MadCore that implements S is loaded
            @test MadCore.default_options(S) isa MadCore.AbstractOptions
        end
        # the GPU defaults of MadNLPCoreGPUExt (preset and shifted-preset solver) apply to VT models
        GPUExt = Base.get_extension(MadNLPCore, :MadNLPCoreGPUExt)
        @test GPUExt !== nothing
        M = MadNLPCore.AbstractNLPModel{T, VT{T}}
        @test which(MadNLPCore.default_preset, Tuple{M}).module === GPUExt
        @test which(MadNLPCore.shifted_sparse_solver, Tuple{M}).module === GPUExt
        # Krylov is loaded, so ShiftedPreset refines with GMRES
        @test Base.get_extension(MadCore, :MadCoreKrylovExt) !== nothing
    end
    functional || return

    hs15() = MadCore.SparseWrapperModel(VT, MadNLPCore.HS15Model(; T))
    solve(nlp; kw...) = MadNLPCore.madnlp(nlp; print_level = MadNLPCore.ERROR, kw...)
    linear_options(nlp, opt) = MadCore.default_options(nlp, opt.preset, opt.kkt_system, opt.linear_solver)

    @testset "ShiftedPreset, the default on $VT" begin
        nlp = hs15()
        opt = MadNLPCore.MadNLPOptions{T}(nlp)
        @test opt.preset === MadNLPCore.ShiftedPreset
        @test opt.kkt_system === MadNLPCore.SparseKKTSystem
        @test opt.linear_solver === sparse_solver
        @test opt.kkt_scaler isa MadCore.RuizScaler
        @test opt.dual_shift === MadNLPCore.preset_perturbation(T)
        @test opt.iterator === MadCore.KrylovIterator
        @test opt.barrier isa MadNLPCore.QualityFunctionUpdate{T}
        @test opt.barrier.sigma_max == 2 && opt.barrier.mu_min ≈ T(1.0e-3) * opt.tol
        @test opt.slack_reset
        check_linear_options(MadNLPCore.ShiftedPreset, linear_options(nlp, opt))
        @test solve(nlp).status == MadNLPCore.SOLVE_SUCCEEDED
    end
    @testset "CondensedPreset" begin
        nlp = hs15()
        opt = MadNLPCore.MadNLPOptions{T}(nlp; preset = MadNLPCore.CondensedPreset)
        @test opt.kkt_system === MadNLPCore.SparseCondensedKKTSystem
        @test opt.linear_solver === sparse_solver
        @test opt.kkt_scaler isa MadCore.RuizScaler
        @test opt.barrier isa MadNLPCore.QualityFunctionUpdate{T}
        @test opt.equality_treatment === MadNLPCore.EnforceEquality
        @test opt.equality_shift == 100 * MadNLPCore.preset_perturbation(T)
        check_linear_options(MadNLPCore.CondensedPreset, linear_options(nlp, opt))
        @test solve(nlp; preset = MadNLPCore.CondensedPreset).status == MadNLPCore.SOLVE_SUCCEEDED
    end
    @testset "AugmentedPreset" begin
        nlp = hs15()
        opt = MadNLPCore.MadNLPOptions{T}(nlp; preset = MadNLPCore.AugmentedPreset)
        @test opt.kkt_system === MadNLPCore.SparseKKTSystem
        @test opt.linear_solver === sparse_solver
        @test opt.kkt_scaler isa MadCore.NoScaler && iszero(opt.dual_shift)
        @test opt.barrier isa MadNLPCore.MonotoneUpdate && !opt.slack_reset
        check_linear_options(MadNLPCore.AugmentedPreset, linear_options(nlp, opt))
        @test solve(nlp; preset = MadNLPCore.AugmentedPreset).status == MadNLPCore.SOLVE_SUCCEEDED
    end
    @testset "Condensed KKT system under ShiftedPreset" begin
        # ShiftedPreset sets nothing on the condensed system
        nlp = hs15()
        opt = MadNLPCore.MadNLPOptions{T}(nlp; kkt_system = MadNLPCore.SparseCondensedKKTSystem)
        @test opt.preset === MadNLPCore.ShiftedPreset
        @test opt.kkt_scaler isa MadCore.NoScaler && iszero(opt.dual_shift)
        @test opt.barrier isa MadNLPCore.MonotoneUpdate && !opt.slack_reset
        @test solve(nlp; kkt_system = MadNLPCore.SparseCondensedKKTSystem).status == MadNLPCore.SOLVE_SUCCEEDED
    end
    @testset "Ruiz scaling wraps the linear solver" begin
        solver = MadNLPCore.MadNLPSolver(hs15(); print_level = MadNLPCore.ERROR, kkt_scaler = MadCore.RuizScaler())
        @test solver.kkt.linear_solver.wrapped isa MadCore.ScaledShiftedSolver
        @test MadNLPCore.solve!(solver).status == MadNLPCore.SOLVE_SUCCEEDED
    end
    @testset "get_F accounts for upper bounds" begin
        # one variable with only an upper bound: (xu - x) * zu = (3 - 1) * 2
        empty = VT{T}(undef, 0)
        zero1 = fill!(VT{T}(undef, 1), zero(T))
        F = MadNLPCore.get_F(
            empty, zero1, zero1, zero1, zero1, empty, empty, empty,
            VT(T[3]), VT(T[1]), VT(T[2]), zero(T),
        )
        @test F ≈ 4
    end
    @testset "Sparse CSC matrix products" begin
        A = SparseMatrixCSC{T, Int}(sprand(40, 25, 0.2))
        dA = MadCore._get_sparse_csc(size(A), VT(Int32.(A.colptr)), VT(Int32.(A.rowval)), VT(A.nzval))
        @test SparseMatrixCSC(dA) == A
        x, y = T.(rand(25)), T.(rand(40))
        dy = VT(y)
        mul!(dy, dA, VT(x), T(2), T(3))
        @test Array(dy) ≈ 2 .* (A * x) .+ 3 .* y
        mul!(dy, dA, VT(x), T(2), zero(T))
        @test Array(dy) ≈ 2 .* (A * x)
        dx = VT(x)
        mul!(dx, dA', VT(y), T(2), T(3))
        @test Array(dx) ≈ 2 .* (A' * y) .+ 3 .* x
        mul!(dx, dA', VT(y), one(T), zero(T))
        @test Array(dx) ≈ A' * y
    end
    @testset "Sorting tuples" begin
        v = [(3, 1), (1, 2), (2, 3)]
        dv = VT(v)
        MadCore._sort_tuples!(dv)
        @test Array(dv) == sort(v)
        @test Array(MadCore._sortperm_tuples(VT(v))) == sortperm(v)
        dv = VT(v)
        MadCore._permute_tuples!(dv, VT([3, 1, 2]))
        @test Array(dv) == v[[3, 1, 2]]
    end
    return nothing
end

"""
    check_sds_options(T)

The `check_linear_options` of [`test_gpu_frontend`](@ref) for SparseDirectSolver.jl (`SDSSolver`),
the default sparse solver of RocMadNLP, MtlMadNLP and OneMadNLP: the options that
MadNLPCoreGPUExt sets under each preset, for models with elements of type `T`.
"""
check_sds_options(::Type{T}) where {T} = function (preset, lopt)
    if preset === MadNLPCore.ShiftedPreset
        # LDLᵀ without pivoting after matching, small pivots bounded with their own sign
        @test lopt.sds_factorization === :ldl && lopt.sds_pivoting === :none
        @test lopt.sds_pivot_epsilon == convert(Float64, MadNLPCore.preset_perturbation(T))
        @test lopt.sds_pivot_sign === :keep
        @test lopt.sds_matching == "algo6" && lopt.sds_deferred_analysis && lopt.sds_ir == 0
    elseif preset === MadNLPCore.CondensedPreset
        # Cholesky, without pivot bound, so that a failed factorization retries with a larger shift
        @test lopt.sds_factorization === :cholesky && lopt.sds_pivoting === :none
        @test lopt.sds_pivot_epsilon == 0 && lopt.sds_deferred_analysis
    elseif preset === MadNLPCore.AugmentedPreset
        # LDLᵀ with Bunch-Kaufman pivoting and matching, reanalyzed when a solve is rejected
        @test lopt.sds_factorization === :ldl && lopt.sds_pivoting === :bk
        @test lopt.sds_matching == "algo6" && lopt.sds_deferred_analysis
        @test lopt.sds_reanalyze_on_improve
    end
    return nothing
end

"""
    test_sds_factorizations(VT; T = Float64)

Solve HS15 on `VT` with each factorization and pivoting of `SDSSolver` on the condensed system,
where a Cholesky factorization applies.
"""
function test_sds_factorizations(VT::Type; T::Type = Float64)
    @testset "SDSSolver: $factorization, $pivoting" for (factorization, pivoting) in (
            (:cholesky, :none), (:ldl, :none), (:ldl, :bk),
        )
        nlp = MadCore.SparseWrapperModel(VT, MadNLPCore.HS15Model(; T))
        stats = MadNLPCore.madnlp(
            nlp; preset = MadNLPCore.CondensedPreset, print_level = MadNLPCore.ERROR,
            linear_solver = MadCore.SDSSolver, sds_factorization = factorization, sds_pivoting = pivoting,
        )
        @test stats.status == MadNLPCore.SOLVE_SUCCEEDED
    end
    return nothing
end

end # module GPUFrontendSuite
