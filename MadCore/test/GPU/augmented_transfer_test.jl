# The augmented and condensed KKT matrices assembled on the device equal the host's. HS15 has a bounded
# variable, so the COO form of the matrix carries two entries in a diagonal slot (the Hessian
# diagonal and the primal-dual diagonal), which the device transfer! must sum.
_host_csc(A::SparseArrays.SparseMatrixCSC) = A
_host_csc(A) = SparseArrays.SparseMatrixCSC(size(A)..., Array(A.colPtr), Array(A.rowVal), Array(A.nzVal))

function test_augmented_transfer(AT, linear_solver)
    return @testset "$(nameof(kkt_system)) matrix on $(nameof(AT))" for (kkt_system, preset) in (
            (MadNLP.SparseKKTSystem, MadNLP.AugmentedPreset), (MadNLP.SparseCondensedKKTSystem, MadNLP.CondensedPreset),
        )
        MNC = MadNLP.MadNLPCore
        nlp = MNC.HS15Model()
        kw = (; kkt_system, preset, print_level = MadNLP.ERROR)
        host = MadNLP.MadNLPSolver(nlp; linear_solver = MadNLP.LapackCPUSolver, kw...)
        device = MadNLP.MadNLPSolver(MadNLP.SparseWrapperModel(AT, nlp); linear_solver, kw...)
        Ks = map((host, device)) do solver
            MNC.initialize!(solver)
            MNC.set_aug_diagonal!(solver.kkt, solver)
            MNC.compress_hessian!(solver.kkt)
            MNC.compress_jacobian!(solver.kkt)
            MadNLP.MadCore.build_kkt!(solver.kkt)
            return Matrix(_host_csc(solver.kkt.aug_com))
        end
        @test size(Ks[1]) == size(Ks[2])
        @test any(!iszero, Ks[1])
        @test Ks[2] ≈ Ks[1]
    end
end
