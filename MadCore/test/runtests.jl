using Test, MadCore, SparseArrays, LinearAlgebra

@testset "MadCore" begin
    @testset "Linear solver markers without their backend" begin
        # MUMPS_seq_jll is not a test dependency, so its extension is not loaded.
        err = try
            MadCore.create_linear_solver(MumpsSolver, sparse([1.0;;]))
        catch e
            e
        end
        @test err isa MethodError
        @test occursin("Load MUMPS_seq_jll", sprint(showerror, err))
        @test_throws MethodError MadCore.default_options(MumpsSolver)
    end

    @testset "LinearSolverBarrier forwards is_factorized" begin
        struct FailedSolver <: MadCore.AbstractLinearSolver{Float64} end
        MadCore.is_factorized(::FailedSolver) = false
        @test !MadCore.is_factorized(MadCore.LinearSolverBarrier(FailedSolver()))
    end

    @testset "ScaledShiftedSolver forwards is_factorized and is_async" begin
        struct FailedAsyncSolver <: MadCore.AbstractLinearSolver{Float64} end
        MadCore.create_linear_solver(::Type{FailedAsyncSolver}, A; kwargs...) = FailedAsyncSolver()
        MadCore.factorize!(S::FailedAsyncSolver) = S
        MadCore.is_factorized(::FailedAsyncSolver) = false
        MadCore.is_async(::FailedAsyncSolver) = true
        # lower triangle of [2 1; 1 0], the zero diagonal entry stored
        A = sparse([1, 2, 2], [1, 1, 2], [2.0, 1.0, 0.0])
        S = MadCore.create_kkt_linear_solver(FailedAsyncSolver, A, 1; opt = nothing, dual_shift = 1.0e-8)
        @test S isa MadCore.ScaledShiftedSolver
        MadCore.factorize!(S)
        @test !MadCore.is_factorized(S)
        @test MadCore.is_async(S)
    end

    # a given permutation, as an ordering of the KKT system
    struct GivenOrdering <: MadCore.AbstractOrdering
        perm::Vector{Int}
    end
    MadCore.ordering_permutation(o::GivenOrdering, ::SparseMatrixCSC) = o.perm

    @testset "Orderings without their backend" begin
        # Metis and AMD are not test dependencies, so their extensions are not loaded.
        A = sparse([1, 2, 2], [1, 1, 2], [2.0, 1.0, 0.0])
        for (o, pkg) in ((MetisOrdering(), "Metis"), (AMDOrdering(), "AMD"))
            err = try
                MadCore.ordering_permutation(o, A)
            catch e
                e
            end
            @test err isa MethodError
            @test occursin("Load $pkg", sprint(showerror, err))
        end
        @test MadCore.ordering_permutation(DefaultOrdering(), A) == [1, 2]
    end

    @testset "An ordering needs a solver that accepts a permutation" begin
        A = sparse([1, 2, 2], [1, 1, 2], [2.0, 1.0, 0.0])
        @test_throws ArgumentError MadCore.create_kkt_linear_solver(FailedAsyncSolver, A, 1; opt = nothing, kkt_ordering = GivenOrdering([2, 1]))
        @test_throws ArgumentError MadCore.create_kkt_linear_solver(LapackCPUSolver, A, 1; kkt_ordering = GivenOrdering([2, 1]))
        # an ordering that does not return a permutation
        @test_throws "did not return a permutation" MadCore.create_kkt_linear_solver(FailedAsyncSolver, A, 1; opt = nothing, kkt_ordering = GivenOrdering([1, 1]))
    end

    @testset "LDLSolver through its extension" begin
        using LDLFactorizations
        @test MadCore.is_supported(LDLSolver, Float64)
        @test MadCore.input_type(LDLSolver) == :csc
        @test MadCore.default_options(LDLSolver) isa MadCore.AbstractOptions

        # Lower triangle of a symmetric indefinite matrix, as passed by the KKT systems.
        A = sparse([4.0 1.0 0.0; 1.0 -3.0 2.0; 0.0 2.0 5.0])
        tril_A = SparseMatrixCSC{Float64,Int32}(tril(A))
        solver = MadCore.create_linear_solver(LDLSolver, tril_A)
        @test solver isa MadCore.AbstractLinearSolver
        @test parentmodule(typeof(solver)) === Base.get_extension(MadCore, :MadCoreLDLExt)
        MadCore.factorize!(solver)
        @test MadCore.is_factorized(solver)
        b = [1.0, 2.0, 3.0]
        x = copy(b)
        MadCore.solve_linear_system!(solver, x)
        @test A * x ≈ b
        @test MadCore.inertia(solver) == (2, 0, 1)

        # the same matrix in a given pivot order, handed to LDLFactorizations as its P
        opt = MadCore.default_options(LDLSolver)
        S = MadCore.create_kkt_linear_solver(LDLSolver, tril_A, 2; opt, kkt_ordering = GivenOrdering([3, 1, 2]))
        @test S.inner.P == [3, 1, 2]
        @test opt.ldl_user_perm === nothing
        MadCore.factorize!(S)
        x = copy(b)
        MadCore.solve_linear_system!(S, x)
        @test A * x ≈ b
        @test MadCore.inertia(S) == (2, 0, 1)
    end

    @testset "Every status has a message" begin
        opt = (tol = 1.0e-8, acceptable_tol = 1.0e-6)
        for status in instances(MadCore.Status)
            status in (
                MadCore.INITIAL, MadCore.REGULAR, MadCore.RESTORE, MadCore.ROBUST,
                MadCore.LINESEARCH_SUCCEEDED,
            ) && continue
            @test MadCore.get_status_output(status, opt) isa String
        end
    end

    @testset "Public API" begin
        names = MadCore.public_names()
        @test allunique(names)
        @test all(name -> isdefined(MadCore, name), names)
        @test !any(startswith("_"), string.(names))
        @test !(:set_kkt! in names)
        @test !(:defined_names in names)
        if VERSION >= v"1.11"
            @test all(name -> Base.ispublic(MadCore, name), names)
            @test !Base.ispublic(MadCore, :defined_names)
        end
    end

    include("gesdd.jl")
    include("syevd.jl")
    include("syevr.jl")

    @testset "LapackCPUSolver" begin
        n = 12
        for T in (Float32, Float64), alg in (MadCore.BUNCHKAUFMAN, MadCore.LU, MadCore.QR, MadCore.EVD, MadCore.CHOLESKY)
            B = rand(T, n, n)
            A = Matrix(Symmetric(B * B' + n * I))
            alg == MadCore.CHOLESKY || (A[1, 1] = -A[1, 1])
            opt = MadCore.LapackOptions(lapack_algorithm = alg)
            M = MadCore.create_linear_solver(MadCore.LapackCPUSolver, Matrix(LowerTriangular(A)); opt)
            @test M isa MadCore.LapackCPUSolver{T}
            @test M isa MadCore.AbstractLapackSolver{T, alg}
            MadCore.factorize!(M)
            @test MadCore.is_factorized(M)
            b = ones(T, n)
            x = copy(b)
            MadCore.solve_linear_system!(M, x)
            @test A * x ≈ b rtol = (T == Float32 ? 1.0e-3 : 1.0e-9)
            if alg in (MadCore.BUNCHKAUFMAN, MadCore.EVD)
                @test MadCore.inertia(M) == (n - 1, 0, 1)
            end
        end
        # A singular matrix, and an indefinite one for `CHOLESKY`, is not factorized.
        for alg in (MadCore.BUNCHKAUFMAN, MadCore.LU, MadCore.CHOLESKY)
            A = alg == MadCore.CHOLESKY ? [1.0 0.0; 0.0 -1.0] : zeros(2, 2)
            opt = MadCore.LapackOptions(lapack_algorithm = alg)
            M = MadCore.create_linear_solver(MadCore.LapackCPUSolver, A; opt)
            MadCore.factorize!(M)
            @test !MadCore.is_factorized(M)
        end
        # A sparse host matrix is copied into the dense factor.
        As = sparse(Matrix(LowerTriangular(Matrix(Symmetric(rand(6, 6) + 6I)))))
        M = MadCore.LapackCPUSolver(As)
        @test M isa MadCore.LapackCPUSolver && M.fact isa Matrix{Float64}
    end

    @testset "equilibration_factors" begin
        # a badly scaled 3 × 3 matrix, with an explicit zero, an Inf and an empty column
        I = [1, 1, 2, 2, 3, 3, 3]
        J = [1, 2, 1, 2, 2, 1, 4]
        V = [1.0e4, 1.0e-2, 3.0, 0.0, 5.0e2, Inf, 2.0e-3]
        A = zeros(3, 4)
        for k in eachindex(V)
            isfinite(V[k]) && (A[I[k], J[k]] += V[k])
        end
        for method in (:ruiz, :geomean, :geomean_ruiz)
            Dr, Dc = MadCore.equilibration_factors(I, J, V, 3, 4; method, max_iter = 100, tol = 1.0e-8, pow2 = false)
            S = Dr .* A .* Dc'
            @test all(isfinite, Dr) && all(isfinite, Dc) && all(>(0), Dr) && all(>(0), Dc)
            @test Dc[3] == 1 # empty column
            if method !== :geomean
                # Ruiz brings the ∞-norm of every nonempty row and column to one
                @test all(i -> maximum(abs, S[i, :]) ≈ 1, 1:3)
                @test all(j -> maximum(abs, S[:, j]) ≈ 1, (1, 2, 4))
            else
                # the nonzeros form a tree (no cycle), so the geometric mean scaling can
                # bring them all to one
                nz = filter(!iszero, abs.(S))
                @test all(≈(1; rtol = 1.0e-6), nz)
            end
        end
        # powers of two, rows only
        Dr, Dc = MadCore.equilibration_factors(I, J, V, 3, 4; scale_cols = false)
        @test all(==(1), Dc)
        @test all(d -> d == exp2(round(log2(d))), Dr)
        # an empty matrix and the element type
        Dr, Dc = MadCore.equilibration_factors(Int[], Int[], Float32[], 2, 3)
        @test Dr == ones(Float32, 2) && Dc == ones(Float32, 3)
        @test_throws ArgumentError MadCore.equilibration_factors(I, J, V, 3, 4; method = :foo)
    end
end
