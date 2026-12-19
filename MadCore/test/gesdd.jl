module TestGesdd

using Test
import LinearAlgebra as LA
import MadCore

allocated_gesdd(ws, A) = @allocated MadCore.gesdd!(ws, A)

@testset "GESDD overwrite workspace" begin
    sizes = ((0, 0), (0, 3), (3, 0), (1, 1), (3, 3), (5, 3), (3, 5), (40, 32))
    for T in (Float32, Float64), (m, n) in sizes
        input = T[sin(i + 2j) + (i == j) for i in 1:m, j in 1:n]
        parent = fill(T(NaN), m + 2, n)
        A = view(parent, 2:(m + 1), :)
        ws = MadCore.GesddWorkspace(A)
        for scale in (one(T), T(2))
            A .= scale .* input
            U, S, Vt = MadCore.gesdd!(ws, A)
            @test (m >= n ? U : Vt) === A
            @test size(U) == (m, min(m, n))
            @test size(Vt) == (min(m, n), n)
            @test issorted(S; rev = true)
            @test all(>=(0), S)
            @test U * LA.Diagonal(S) * Vt ≈ scale * input
            @test all(isnan, parent[1, :])
            @test all(isnan, parent[end, :])
        end
        copyto!(A, input)
        @test allocated_gesdd(ws, A) == 0
    end

    # The small singular value is lost if computed via the Gram matrix.
    for T in (Float32, Float64)
        δ = eps(T)
        A = T[1 1; 0 δ]
        _, S, _ = MadCore.gesdd!(MadCore.GesddWorkspace(A), A)
        @test S[2] ≈ δ / sqrt(T(2))
    end

    A = zeros(3, 2)
    ws = MadCore.GesddWorkspace(A)
    @test_throws DimensionMismatch MadCore.gesdd!(ws, zeros(2, 3))
    @test_throws ErrorException MadCore.gesdd!(ws, view(zeros(6, 2), 1:2:6, :))
    @test_throws ArgumentError MadCore.gesdd!(ws, view(A, :, 2:-1:1))
    A[1] = NaN
    @test_throws ArgumentError MadCore.gesdd!(ws, A)
end

end
