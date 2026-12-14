module TestSyevr

using Test
import LinearAlgebra as LA
import MadCore

allocated_syevr(ws, A) = @allocated MadCore.syevr!(ws, 'U', A)

@testset "SYEVR eigenvalue workspace" begin
    for T in (Float32, Float64), n in (0, 1, 4, 40)
        input = Matrix(LA.SymTridiagonal(T.(1:n), ones(T, max(0, n - 1))))
        expected = LA.eigvals(LA.Symmetric(input))
        parent = fill(T(NaN), n + 2, n)
        A = view(parent, 2:(n + 1), :)
        ws = MadCore.SyevrWorkspace(A)
        for uplo in ('U', 'L')
            copyto!(A, input)
            for j in axes(A, 2), i in axes(A, 1)
                if uplo == 'U' ? i > j : i < j
                    A[i, j] = T(NaN)
                end
            end
            values = MadCore.syevr!(ws, uplo, A; abstol = eps(T))
            @test values ≈ expected
            @test all(isnan, parent[1, :])
            @test all(isnan, parent[end, :])
            copyto!(A, 2input)
            @test MadCore.syevr!(ws, uplo, A) === values
            @test values ≈ 2expected
        end
        copyto!(A, input)
        @test allocated_syevr(ws, A) == 0
    end

    A = zeros(3, 3)
    ws = MadCore.SyevrWorkspace(A)
    @test_throws DimensionMismatch MadCore.SyevrWorkspace(zeros(3, 2))
    @test_throws DimensionMismatch MadCore.syevr!(ws, 'U', zeros(2, 3))
    @test_throws ArgumentError MadCore.syevr!(ws, 'X', A)
    @test_throws ErrorException MadCore.syevr!(ws, 'L', view(zeros(6, 3), 1:2:6, :))
    @test_throws ArgumentError MadCore.syevr!(ws, 'L', view(A, :, 3:-1:1))
    A[3, 1] = NaN
    @test_throws ArgumentError MadCore.syevr!(ws, 'L', A)
end

end
