cuda_testset = [
    [
        "CUDSS, Ruiz scaling, dual shift",
        () -> MadNLP.Optimizer(
            kkt_system = MadNLP.SparseKKTSystem,
            linear_solver = MadCore.CUDSSSolver,
            cudss_pivot_epsilon = 1.0e-10,
            kkt_scaler = MadNLP.RuizScaler(),
            dual_shift = 1.0e-10,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "CUDSS, Jacobi scaling",
        () -> MadNLP.Optimizer(
            kkt_system = MadNLP.SparseKKTSystem,
            linear_solver = MadCore.CUDSSSolver,
            kkt_scaler = MadNLP.JacobiScaler(),
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    # Temporarily commented out since LapackCUDASolver does not currently support sparse callbacks
    [
        "CUDSS",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR
        ),
        [],
    ],
    [
        "CUDSS-AMD",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_ordering = MadCore.AMDOrdering(),
        ),
        [],
    ],
    [
        "CUDSS-METIS",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_ordering = MadCore.MetisOrdering(),
        ),
        [],
    ],
    [
        "SDS-METIS",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            kkt_ordering = MadCore.MetisOrdering(),
        ),
        [],
    ],
    [
        "CUDSS-IR",
        # cuDSS's refinement fails (CUDSS_STATUS_IR_FAILED) on eigmina when matching and the
        # pivot epsilon of the default preset are both on
        () -> MadNLP.Optimizer(
            kkt_system = MadNLP.SparseCondensedKKTSystem,
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_ir = 1,
            cudss_matching = false,
        ),
        [],
    ],
    [
        "CUDSS-HYBRID",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_hybrid_memory = true,
        ),
        [],
    ],
    [
        "CUDSS-NOPIVOTING",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_pivoting = false,
        ),
        [],
    ],
    [
        # Bunch-Kaufman pivoting with matching: the analysis reads the values, so it is
        # deferred to the first factorization and redone when a solve is rejected
        "CUDSS-BUNCHKAUFMAN",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_pivot_type = 'B',
            cudss_matching = true,
            cudss_deferred_analysis = true,
            cudss_reanalyze_on_improve = true,
        ),
        [],
    ],
    [
        "CUDSS-ANALYSIS-EACH",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_matching = true,
            cudss_analysis_each_factorization = true,
        ),
        [],
    ],
    [
        "CUDSS-NOREFACTORIZATION",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            cudss_pivot_type = 'B',
            cudss_refactorization = false,
        ),
        [],
    ],
    [
        "Formulation K2",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_system = MadNLP.SparseKKTSystem,
        ),
        [],
    ],
    [
        "Formulation K2, slacks eliminated",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem},
        ),
        [],
    ],
    [
        "Formulation K2.5",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_system = MadNLP.ScaledSparseKKTSystem,
        ),
        [],
    ],
    [
        "Formulation K2.5, slacks eliminated",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.CUDSSSolver,
            print_level = MadNLP.ERROR,
            kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.ScaledSparseKKTSystem},
        ),
        [],
    ],
    [
        "LapackGPU-BUNCHKAUFMAN",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackCUDASolver,
            lapack_algorithm = MadNLP.BUNCHKAUFMAN,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackGPU-LU",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackCUDASolver,
            lapack_algorithm = MadNLP.LU,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackGPU-QR",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackCUDASolver,
            lapack_algorithm = MadNLP.QR,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackGPU-EVD",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackCUDASolver,
            lapack_algorithm = MadNLP.EVD,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackGPU-CHOLESKY",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackCUDASolver,
            lapack_algorithm = MadNLP.CHOLESKY,
            print_level = MadNLP.ERROR,
        ),
        ["infeasible", "lootsma", "eigmina", "lp_examodels_issue75"], # KKT system not PD
    ],
    [
        "SDS",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "SDS-BUNCHKAUFMAN",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            preset = MadNLP.AugmentedPreset,
        ),
        [],
    ],
    [
        "SDS-ANALYSIS-EACH",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            sds_matching = "algo6",
            sds_analysis_each_factorization = true,
        ),
        [],
    ],
    [
        "SDS-CONDENSED",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            preset = MadNLP.CondensedPreset,
        ),
        [],
    ],
]

rocm_testset = [
    [
        "LapackROCmSolver-LU",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackROCmSolver,
            lapack_algorithm = MadNLP.LU,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackROCmSolver-QR",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackROCmSolver,
            lapack_algorithm = MadNLP.QR,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackROCmSolver-EVD",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackROCmSolver,
            lapack_algorithm = MadNLP.EVD,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "LapackROCmSolver-CHOLESKY",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.LapackROCmSolver,
            lapack_algorithm = MadNLP.CHOLESKY,
            print_level = MadNLP.ERROR,
        ),
        ["infeasible", "lootsma", "eigmina", "lp_examodels_issue75"], # KKT system not PD
    ],
    [
        "SDS",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
        ),
        [],
    ],
    [
        "SDS-BUNCHKAUFMAN",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            preset = MadNLP.AugmentedPreset,
        ),
        [],
    ],
    [
        "SDS-ANALYSIS-EACH",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            sds_matching = "algo6",
            sds_analysis_each_factorization = true,
        ),
        [],
    ],
    [
        "SDS-CONDENSED",
        () -> MadNLP.Optimizer(
            linear_solver = MadCore.SDSSolver,
            print_level = MadNLP.ERROR,
            preset = MadNLP.CondensedPreset,
        ),
        [],
    ],
]

@testset "GPU solvers" begin
    if HAS_CUDA && CUDA.functional()
        MadNLPTests.test_linear_solver(MadCore.LapackCUDASolver, Float32)
        MadNLPTests.test_linear_solver(MadCore.LapackCUDASolver, Float64)
        # Test LapackGPU wrapper
        for (name, optimizer_constructor, exclude) in cuda_testset
            test_madnlp(name, optimizer_constructor, exclude; Arr = CuArray)
        end
    end
    if HAS_AMDGPU && AMDGPU.functional()
        MadNLPTests.test_linear_solver(MadCore.LapackROCmSolver, Float32)
        MadNLPTests.test_linear_solver(MadCore.LapackROCmSolver, Float64)
        for (name, optimizer_constructor, exclude) in rocm_testset
            test_madnlp(name, optimizer_constructor, exclude; Arr = ROCArray)
        end
    end
end

# One scaling sweep on the device against the host, over a pattern with both triangles that has
# a column longer than MadCore.SCALING_LONG_COLUMN (its own work group) and many short ones.
function test_scaling_sweep(Arr)
    MC = MadNLP.MadCore
    n = 3000
    nlong = MC.SCALING_LONG_COLUMN + 1000
    A = SparseArrays.spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
    A[2:nlong, 1] .= 1.0
    A[1, 2:nlong] .= 1.0
    long_cols = findall(>(MC.SCALING_LONG_COLUMN), diff(A.colptr))
    @test long_cols == [1]
    absnz = rand(SparseArrays.nnz(A)) .+ 0.1
    d = rand(n) .+ 0.5
    dnew = similar(d)
    MC.scaling_sweep!(dnew, d, A.colptr, A.rowval, absnz, long_cols)
    dnew_device = Arr(zeros(n))
    MC.scaling_sweep!(dnew_device, Arr(d), Arr(Int32.(A.colptr)), Arr(Int32.(A.rowval)), Arr(absnz), Arr(Int32.(long_cols)))
    return @test Array(dnew_device) ≈ dnew
end

@testset "Scaling sweep with a long column" begin
    HAS_CUDA && CUDA.functional() && test_scaling_sweep(CuArray)
    HAS_AMDGPU && AMDGPU.functional() && test_scaling_sweep(ROCArray)
end

# A given permutation, to check that the linear solver factorizes in the order it is handed.
struct GivenOrdering <: MadCore.AbstractOrdering
    perm::Vector{Int}
end
MadCore.ordering_permutation(o::GivenOrdering, ::SparseArrays.SparseMatrixCSC) = o.perm

# The lower triangle of an arrowhead matrix whose dense row and column come first: eliminated
# first, it fills the whole factor; eliminated last, it fills nothing.
function arrowhead(n)
    d = [i == 1 ? 4.0n : (iseven(i) ? -4.0 : 4.0) for i in 1:n]
    return SparseArrays.sparse(vcat(1:n, 2:n), vcat(1:n, fill(1, n - 1)), vcat(d, ones(n - 1)), n, n)
end

function test_given_order(ls, factor_size)
    n = 40
    A = arrowhead(n)
    K = A + copy(A') - SparseArrays.spdiagm(0 => [A[i, i] for i in 1:n])
    b = randn(n)
    sizes = map((vcat(2:n, 1), collect(1:n))) do p
        S = MadCore.create_kkt_linear_solver(ls, CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(A), n; kkt_ordering = GivenOrdering(p))
        MadCore.factorize!(S)
        x = Array(MadCore.solve_linear_system!(S, CuVector(b)))
        @test K * x ≈ b
        @test MadCore.inertia(S) == (n ÷ 2, 0, n ÷ 2)
        factor_size(S)
    end
    # the dense column last fills nothing, first the whole factor: the solver keeps the order
    # it is handed, where its own ordering would have avoided the fill of the second
    @test sizes[1] < 3n
    return @test sizes[2] > n^2 / 4
end

@testset "kkt_ordering is the pivot order of the GPU solver" begin
    if HAS_CUDA && CUDA.functional()
        @testset "CUDSSSolver" test_given_order(MadCore.CUDSSSolver, S -> CUDSS.cudss_get(S.inner, "lu_nnz"))
        @testset "SDSSolver" test_given_order(MadCore.SDSSolver, S -> SparseDirectSolver.getparam(S.inner, "lu_nnz"))
    end
end

# The merged reductions of each phase on the device, against the MadCore host methods, with
# empty segments (no constraints; no bounds) among the cases.
function test_phase_values(Arr)
    MC = MadCore
    for (m, n, nlb, nub) in ((50, 80, 30, 20), (0, 80, 30, 20), (50, 80, 0, 0))
        x = randn(n); xl = x .- rand(n) .- 0.1; xu = x .+ rand(n) .+ 0.1
        dx, f, zl, zu, jacl = randn(n), randn(n), rand(n), rand(n), randn(n)
        y, c = randn(m), randn(m)
        ind_lb, ind_ub = collect(1:2:n)[1:nlb], collect(2:3:n)[1:nub]   # some variables have both bounds
        zl_r, zu_r, dzl, dzu = rand(nlb) .+ 0.1, rand(nub) .+ 0.1, randn(nlb), randn(nub)
        mu, tau, s_max, obj = 0.1, 0.99, 100.0, 1.5
        # host and device arguments: the bounded entries are views through index vectors
        function args(A)
            dev(v) = A(v)
            X, XL, XU, DX = dev(x), dev(xl), dev(xu), dev(dx)
            Ilb, Iub = A(ind_lb), A(ind_ub)
            x_lr, xl_r, dx_lr = @inbounds(view(X, Ilb)), @inbounds(view(XL, Ilb)), @inbounds(view(DX, Ilb))
            x_ur, xu_r, dx_ur = @inbounds(view(X, Iub)), @inbounds(view(XU, Iub)), @inbounds(view(DX, Iub))
            return (;
                X, XL, XU, DX, x_lr, xl_r, dx_lr, x_ur, xu_r, dx_ur, Y = dev(y), C = dev(c), F = dev(f), ZL = dev(zl), ZU = dev(zu),
                JACL = dev(jacl), ZLR = dev(zl_r), ZUR = dev(zu_r), DZL = dev(dzl), DZU = dev(dzu),
            )
        end
        phases(a) = (
            MC.get_convergence_values(a.Y, a.C, a.x_lr, a.xl_r, a.ZLR, a.xu_r, a.x_ur, a.ZUR, a.F, a.ZL, a.ZU, a.JACL, s_max),
            MC.get_line_search_values(obj, a.C, a.x_lr, a.xl_r, a.ZLR, a.DZL, a.xu_r, a.x_ur, a.ZUR, a.DZU, a.F, a.X, a.XL, a.XU, a.DX, mu, tau),
            MC.get_trial_values(obj, a.C, a.x_lr, a.xl_r, a.xu_r, a.x_ur, mu),
            MC.get_quality_steps(a.X, a.XL, a.XU, a.DX, a.ZLR, a.ZUR, a.DZL, a.DZU, tau),
            MC.get_quality_compl(a.x_lr, a.xl_r, a.dx_lr, a.ZLR, a.DZL, a.x_ur, a.xu_r, a.dx_ur, a.ZUR, a.DZU, 0.5, 0.7),
        )
        host, device = phases(args(Vector)), phases(args(Arr))
        for (h, d) in zip(host, device)
            @test keys(h) == keys(d)
            @test all(isapprox.(collect(d), collect(h); rtol = 1.0e-10, atol = 1.0e-12))
        end
        # the measures of the unscaled problem: the last ns entries of x are the slacks of the rows ind_ineq
        if m > 0
            ns = 10
            ind_ineq = collect(m:-4:1)[1:ns]
            ind_eq = setdiff(1:m, ind_ineq)
            con_scale, xs = rand(m) .+ 0.01, copy(x)
            xs[(n - ns + 1):n] .= randn(ns) .* 2
            unscaled(A) = (a = args(A);
                MC.get_unscaled_values(a.F, a.ZL, a.ZU, a.JACL, a.C, A(xs), a.XL, a.XU, A(ind_eq), A(ind_ineq), A(con_scale), n - ns))
            h, d = unscaled(Vector), unscaled(Arr)
            @test h.inf_du > 0 && h.constr_viol > 0
            @test all(isapprox.(collect(d), collect(h); rtol = 1.0e-10, atol = 1.0e-12))
            # with slacks held at the right-hand side of their row
            keep = [isodd(k) ? 1.0 : 0.0 for k in 1:ns]
            unscaled_held(A) = (
                a = args(A);
                MC.get_unscaled_values(a.F, a.ZL, a.ZU, a.JACL, a.C, A(xs), a.XL, a.XU, A(ind_eq), A(ind_ineq), A(con_scale), n - ns, A(keep))
            )
            h, d = unscaled_held(Vector), unscaled_held(Arr)
            @test all(isapprox.(collect(d), collect(h); rtol = 1.0e-10, atol = 1.0e-12))
        end
    end
    return
end

@testset "Merged reductions of each phase" begin
    HAS_CUDA && CUDA.functional() && test_phase_values(CuArray)
    HAS_AMDGPU && AMDGPU.functional() && test_phase_values(ROCArray)
end
