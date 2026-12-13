module TestSyevd

using Test
import LinearAlgebra as LA
import MadCore

allocated_syevd(ws, A) = @allocated MadCore.syevd!(ws, 'U', A)

@testset "SYEVD workspace" begin
    for T in (Float32, Float64), n in (0, 1, 4, 40)
        input = Matrix(LA.SymTridiagonal(T.(1:n), ones(T, max(0, n - 1))))
        expected = LA.eigvals(LA.Symmetric(input))
        parent = fill(T(NaN), n + 2, n)
        A = view(parent, 2:(n + 1), :)
        ws = MadCore.SyevdWorkspace(A)
        for uplo in ('U', 'L')
            copyto!(A, input)
            for j in axes(A, 2), i in axes(A, 1)
                if uplo == 'U' ? i > j : i < j
                    A[i, j] = T(NaN)
                end
            end
            values, vectors = MadCore.syevd!(ws, uplo, A)
            @test vectors === A
            @test values ≈ expected
            @test input * vectors ≈ vectors * LA.Diagonal(values)
            @test all(isnan, parent[1, :])
            @test all(isnan, parent[end, :])
        end
        # The existing EVD solver uses the lower triangle and the same LAPACK call.
        if n > 0
            opt = MadCore.LapackOptions(lapack_algorithm = MadCore.EVD)
            solver = MadCore.LapackCPUSolver(Matrix(LA.LowerTriangular(input)); opt)
            MadCore.factorize!(solver)
            b = ones(T, n)
            @test input * MadCore.solve!(solver, copy(b)) ≈ b
        end
        copyto!(A, input)
        @test allocated_syevd(ws, A) == 0
    end

    A = zeros(3, 3)
    ws = MadCore.SyevdWorkspace(A)
    @test_throws DimensionMismatch MadCore.SyevdWorkspace(zeros(3, 2))
    @test_throws DimensionMismatch MadCore.syevd!(ws, 'L', zeros(2, 2))
    @test_throws ArgumentError MadCore.syevd!(ws, 'X', A)
    @test_throws ErrorException MadCore.syevd!(ws, 'U', view(zeros(6, 3), 1:2:6, :))
    @test_throws ArgumentError MadCore.syevd!(ws, 'L', view(A, :, 3:-1:1))
    A[1, 3] = NaN
    @test_throws ArgumentError MadCore.syevd!(ws, 'U', A)
end

end
