import Random, SparseArrays

# reset!: reusable solvers.
_solver(nlp; options...) = MadNLPSolver(nlp; print_level = MadNLP.ERROR, options...)
_solved(nlp; options...) = (solver = _solver(nlp; options...); MadNLP.solve!(solver); solver)
# two solves with the same status, iterations, solution, multipliers and objective, bit for bit
_same_solve(a, b) = a.status == b.status && a.iter == b.iter && a.solution == b.solution && a.multipliers == b.multipliers &&
    a.multipliers_L == b.multipliers_L && a.multipliers_U == b.multipliers_U && a.objective == b.objective
# The paths at which the states of two solvers differ, walking fields, array elements and references.
# Never compared: the linear solvers (tested on their own), timings, the logger, and scratch space that
# may hold uninitialized memory after a solve (a new buffer of this kind must be added here).
_skip_field(a, f) = f in (:linear_solver, :scenario_solvers, :logger, :timer, :start_time, :_w1, :_w2, :_w3, :_w4, :buffer3, :wy_eq_buf, :workspace) ||
    endswith(string(f), "_time") || (a isa MadNLP.WatchdogState && occursin("_ref", string(f))) ||
    a isa MadNLP.InertiaFree    # its vectors are written before they are read, at each inertia-free step
# Compared only after a solve: scratch space that the first iteration writes before reading, and the
# watchdog's and the restoration's states, created at their first use.
const _ITERATION_SCRATCH = (
    :x_trial, :c_trial, :x_trial_lr, :x_trial_ur, :d, :p, :dx_lr, :dx_ur,
    :buffer, :buffer2, :aug_com, :diag_buffer, :g_full, :jtv_full, :sk, :yk, :bsk, :last_jv, :U, :V, :watchdog, :RR,
)
function _state_diff(a, b, path = "", seen = IdDict{Any, Nothing}(), out = String[]; skip = ())
    typeof(a) == typeof(b) || return push!(out, "$path (type)")
    if a isa Union{Number, Symbol, AbstractString, Enum, Nothing, AbstractDict}
        isequal(a, b) || push!(out, path)
    elseif a isa AbstractArray
        if size(a) != size(b)
            push!(out, "$path (size)")
        elseif isbitstype(eltype(a))
            isequal(a, b) || push!(out, path)
        else
            foreach(i -> _state_diff(a[i], b[i], "$path[$i]", seen, out; skip), eachindex(a))
        end
    elseif !(a isa Union{Function, Type, Module})
        if ismutable(a)
            haskey(seen, a) && return out
            seen[a] = nothing
        end
        for f in fieldnames(typeof(a))
            (_skip_field(a, f) || f in skip) && continue
            isdefined(a, f) == isdefined(b, f) || (push!(out, "$path.$f (definedness)"); continue)
            isdefined(a, f) && _state_diff(getfield(a, f), getfield(b, f), "$path.$f", seen, out; skip)
        end
    end
    return out
end

# State that a solve can leave and a new solver never has
function _perturb!(solver)
    MadNLP.get_barrier_state(solver).free_mode = false
    ic = MadNLP.get_inertia_corrector(solver)
    ic isa MadNLP.InertiaBased && (ic.jac_degenerate = true; ic.degen_iters = 2)
    (wd = MadNLP.watchdog_state(solver)) === nothing || (wd.in_watchdog = true; wd.shortened_iter = wd.trial_iter = 2)
    it = MadNLP.get_iterator(solver)
    hasproperty(it, :op) && fill!(MadNLP.full(it.op.y), NaN)  # a NaN left in the Krylov operator's buffer
    return solver
end

# min -Σ xᵢ² + Σ xᵢ⁴ / 10  s.t.  Σ xᵢ = b,  x₁ = x₂,  -2 ≤ x ≤ 2: nonconvex, so that the condensed KKT
# system retries its equality shift
struct NonconvexEqQP{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end
NonconvexEqQP(b = 0.5) = NonconvexEqQP(
    NLPModels.NLPModelMeta(
        4; ncon = 2, x0 = fill(0.3, 4), lvar = fill(-2.0, 4), uvar = fill(2.0, 4), lcon = [b, 0.0], ucon = [b, 0.0],
        nnzj = 6, nnzh = 4
    ), NLPModels.Counters()
)
NLPModels.obj(::NonconvexEqQP, x::AbstractVector) = -sum(abs2, x) + sum(x .^ 4) / 10
NLPModels.grad!(::NonconvexEqQP, x::AbstractVector, g::AbstractVector) = (g .= -2 .* x .+ 0.4 .* x .^ 3; g)
NLPModels.cons!(::NonconvexEqQP, x::AbstractVector, c::AbstractVector) = (c[1] = sum(x); c[2] = x[1] - x[2]; c)
NLPModels.jac_structure!(::NonconvexEqQP, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 1, 1, 1, 2, 2]), copyto!(cols, [1, 2, 3, 4, 1, 2]))
NLPModels.jac_coord!(::NonconvexEqQP, x::AbstractVector, vals::AbstractVector) = copyto!(vals, [1.0, 1.0, 1.0, 1.0, 1.0, -1.0])
NLPModels.hess_structure!(::NonconvexEqQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:4), copyto!(cols, 1:4))
NLPModels.hess_coord!(::NonconvexEqQP, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    (vals .= obj_weight .* (-2 .+ 1.2 .* x .^ 2); vals)

# Pirnay et al. (2012), the sIPOPT example, with x₁⁴ in the objective and c₃ = x₁² + x₂² ≤ 1
struct WarmPirnayModel{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    θ::Vector{T}
end
WarmPirnayModel(θ) = WarmPirnayModel(
    NLPModels.NLPModelMeta(
        3; ncon = 3, x0 = fill(0.5, 3), lvar = zeros(3), uvar = fill(Inf, 3),
        lcon = [0.0, 0.0, -Inf], ucon = [0.0, 0.0, 1.0], nnzj = 9, nnzh = 3
    ), NLPModels.Counters(), θ
)
_pirnay_jac(nlp, x) = [6 3 2; nlp.θ[2] 1 -1; 2x[1] 2x[2] 0]
NLPModels.obj(nlp::WarmPirnayModel, x::AbstractVector) = sum(abs2, x) + x[1]^4
NLPModels.grad!(nlp::WarmPirnayModel, x::AbstractVector, g::AbstractVector) = copyto!(g, [2x[1] + 4x[1]^3, 2x[2], 2x[3]])
NLPModels.cons!(nlp::WarmPirnayModel, x::AbstractVector, c::AbstractVector) =
    copyto!(c, [6x[1] + 3x[2] + 2x[3] - nlp.θ[1], nlp.θ[2] * x[1] + x[2] - x[3] - 1, x[1]^2 + x[2]^2])
NLPModels.jac_structure!(nlp::WarmPirnayModel, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, repeat(1:3, 3)), copyto!(cols, repeat(1:3; inner = 3)))
NLPModels.jac_coord!(nlp::WarmPirnayModel, x::AbstractVector, vals::AbstractVector) = copyto!(vals, vec(_pirnay_jac(nlp, x)))
NLPModels.hess_structure!(nlp::WarmPirnayModel, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:3), copyto!(cols, 1:3))
NLPModels.hess_coord!(nlp::WarmPirnayModel, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    copyto!(vals, obj_weight .* [2 + 12x[1]^2, 2, 2] .+ y[3] .* [2, 2, 0])
NLPModels.jac_dense!(nlp::WarmPirnayModel, x::AbstractVector, J::AbstractMatrix) = copyto!(J, _pirnay_jac(nlp, x))
NLPModels.hess_dense!(nlp::WarmPirnayModel, x::AbstractVector, y::AbstractVector, H::AbstractMatrix; obj_weight = 1.0) =
    copyto!(H, SparseArrays.spdiagm(obj_weight .* [2 + 12x[1]^2, 2, 2] .+ y[3] .* [2, 2, 0]))

# min Σₖ (vₖ - θₖ)² + (d - 1)²  s.t.  vₖ + d = 0, θ = (4, 6, 8): a two-stage QP, for the Schur system
_twostage() = MadNLPTests.build_twostage_qp(;
    ns = 3, nv = 1, nd = 1, nc = 1, hess_v = fill(2.0, 1, 3), hess_d = [2.0], g_v = [-8.0 -12.0 -16.0],
    g_d = [-2.0], A_v = ones(1, 1, 3), A_d = ones(1, 1, 3), lcon = zeros(1, 3), ucon = zeros(1, 3),
    lvar_v = fill(-100.0, 1, 3), uvar_v = fill(100.0, 1, 3), lvar_d = [-100.0], uvar_d = [100.0],
)

# min or max (x₁ - 2)² + (x₂ - 1)² + x₃²  s.t.  x₁² + x₂² ≤ b,  x₁ - x₂³ + x₃ = 0,  -10 ≤ x ≤ 10:
# infeasible for b < 0 (restoration and the feasibility fallback). Its `meta` can be replaced.
mutable struct CircQP{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end
_circ_meta(b; nvar = 3, ncon = 2, nnzj = 5, nnzh = 3, minimize = true) = NLPModels.NLPModelMeta(
    nvar; ncon, x0 = [0.5, 0.5, 0.1, zeros(nvar - 3)...], lvar = fill(-10.0, nvar), uvar = fill(10.0, nvar),
    lcon = [-Inf; zeros(ncon - 1)], ucon = [b; zeros(ncon - 1)], nnzj, nnzh, minimize
)
CircQP(b) = CircQP(_circ_meta(b), NLPModels.Counters())
NLPModels.obj(::CircQP, x::AbstractVector) = (x[1] - 2)^2 + (x[2] - 1)^2 + x[3]^2
NLPModels.grad!(::CircQP, x::AbstractVector, g::AbstractVector) = copyto!(g, [2(x[1] - 2), 2(x[2] - 1), 2x[3]])
NLPModels.cons!(::CircQP, x::AbstractVector, c::AbstractVector) = copyto!(c, [x[1]^2 + x[2]^2, x[1] - x[2]^3 + x[3]])
NLPModels.jac_structure!(::CircQP, rows::AbstractVector, cols::AbstractVector) =
    (copyto!(rows, [1, 1, 2, 2, 2]), copyto!(cols, [1, 2, 1, 2, 3]))
NLPModels.jac_coord!(::CircQP, x::AbstractVector, vals::AbstractVector) = copyto!(vals, [2x[1], 2x[2], 1, -3x[2]^2, 1])
NLPModels.hess_structure!(::CircQP, rows::AbstractVector, cols::AbstractVector) = (copyto!(rows, 1:3), copyto!(cols, 1:3))
NLPModels.hess_coord!(::CircQP, x::AbstractVector, y::AbstractVector, vals::AbstractVector; obj_weight = 1.0) =
    copyto!(vals, [2obj_weight + 2y[1], 2obj_weight + 2y[1] - 6x[2] * y[2], 2obj_weight])

# An intermediate callback that records whether an iteration ran inside the watchdog
struct WatchdogSeen <: MadNLP.AbstractUserCallback
    seen::Base.RefValue{Bool}
end
(cb::WatchdogSeen)(solver, mode) = (cb.seen[] |= MadNLP.watchdog_active(solver); true)

# x₇ freed, x₁ fixed, an equality a range and a range an equality
_hold_change!(nlp) = (nlp.meta.lvar[7] = 0.0; nlp.meta.lvar[1] = nlp.meta.uvar[1] = 0.5; nlp.meta.ucon[1] = 1.0; nlp.meta.ucon[2] = 0.0)

@testset "reset!" begin
    @testset "reset!: the linear solver is reset (improve!, reanalyze)" begin
        # MUMPS inside the scaled and shifted wrapper (kkt_scaler), through which reset! forwards
        nlp = WarmPirnayModel([4.5, 1.0])
        options = (; linear_solver = MumpsSolver, kkt_scaler = MadNLP.RuizScaler())
        solver = _solved(nlp; options...)
        ls = MadNLP.get_kkt(solver).linear_solver
        mumps = ls.wrapped.inner
        @test MadNLP.improve!(ls) && mumps.mumps_struc.cntl[1] > mumps.opt.mumps_pivtol
        # a workspace increase, as `factorize!` makes when MUMPS runs out of memory
        mumps.mumps_struc.icntl = Base.setindex(mumps.mumps_struc.icntl, 2 * mumps.opt.mumps_mem_percent, 14)
        MadNLP.reset!(solver; reanalyze = true)
        @test mumps.mumps_struc.cntl[1] == mumps.opt.mumps_pivtol && mumps.mumps_struc.icntl[14] == mumps.opt.mumps_mem_percent
        MadNLP.factorize!(mumps)
        @test mumps.mumps_struc.job == 4                                   # analysis and factorization
        MadNLP.factorize!(mumps)
        @test mumps.mumps_struc.job == 2                                   # then factorization only
        @test _same_solve(MadNLP.solve!(MadNLP.reset!(solver)), MadNLP.solve!(_solver(nlp; options...)))
        # a factorization that redoes the analysis and runs out of workspace retries without it (job 2)
        rng = Random.Xoshiro(1)
        A = SparseArrays.sprand(rng, 300, 300, 0.02)
        A = A + A' + SparseArrays.spdiagm(0 => randn(rng, 300))
        opt = MadNLP.default_options(MumpsSolver)
        opt.mumps_mem_percent, opt.mumps_pivtol = 1, 0.5       # little workspace, many delayed pivots
        M = MadNLP.create_linear_solver(MumpsSolver, SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.tril(A)); opt)
        MadNLP.factorize!(MadNLP.reset!(M; reanalyze = true))
        @test M.mumps_struc.icntl[14] > opt.mumps_mem_percent && M.mumps_struc.job == 2 && M.mumps_struc.info[1] >= 0
    end
    @testset "reset!: reset!(kkt) reaches every linear solver" begin
        # MUMPS keeps `reanalyze` until its next factorization
        schur = _solved(
            _twostage(); kkt_system = MadNLP.SchurComplementKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
            kkt_options = merge(MadNLPTests.schur_opts(; ns = 3, nv = 1, nd = 1, nc = 1), Dict(:schur_scenario_linear_solver => MumpsSolver)),
        )
        kkt = MadNLP.reset!(MadNLP.get_kkt(schur); reanalyze = true)
        @test all(s -> s.reanalyze, kkt.scenario_solvers)
        condensed = _solved(NonconvexEqQP(); preset = MadNLP.CondensedPreset, linear_solver = MumpsSolver)
        # MUMPS inside the ScaledShiftedSolver (CondensedPreset shifts the matrix)
        @test MadNLP.reset!(MadNLP.get_kkt(condensed); reanalyze = true).linear_solver.inner.reanalyze
    end
    @testset "reset!: UmfpackSolver" begin
        # with a column pre-ordering, which a new analysis keeps
        csc = SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.sparse([4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]))
        opt = MadNLP.default_options(MadNLP.UmfpackSolver)
        opt.umfpack_user_perm = [2, 3, 1]          # not UMFPACK's own ordering, [3, 1, 2]
        um = MadNLP.create_linear_solver(MadNLP.UmfpackSolver, csc; opt)
        MadNLP.factorize!(um)
        symbolic = um.inner.symbolic
        # reset! undoes improve! and keeps the analysis
        MadNLP.improve!(um)
        @test um.inner.control[4] > um.opt.umfpack_pivtol
        @test MadNLP.reset!(um) === um && um.inner.control[4] == um.opt.umfpack_pivtol
        MadNLP.factorize!(um)
        @test um.inner.symbolic === symbolic
        # with reanalyze, the next factorization redoes the analysis
        MadNLP.reset!(um; reanalyze = true)
        MadNLP.factorize!(um)
        @test MadNLP.is_factorized(um) && um.inner.symbolic !== symbolic && um.inner.q == [2, 3, 1]
        symbolic = um.inner.symbolic
        MadNLP.factorize!(um)                       # and the one after keeps it
        @test um.inner.symbolic === symbolic
    end
    @testset "reset!: the structure of the model is checked; a failure leaves the solver as it was" begin
        nlp = WarmPirnayModel([4.5, 1.0])
        solver = _solved(nlp)
        status, k, x = MadNLP.get_status(solver), MadNLP.get_cnt(solver).k, copy(MadNLP.full(MadNLP.get_x(solver)))
        unchanged() = MadNLP.get_status(solver) == status && MadNLP.get_cnt(solver).k == k &&
            MadNLP.full(MadNLP.get_x(solver)) == x
        # bound values may change, and which bounds are finite; which rows are equalities may not
        nlp.meta.ucon[1] = 0.1  # an equality becomes a range
        @test_throws "which constraints are equalities" MadNLP.reset!(solver)
        @test unchanged()
        nlp.meta.ucon[1] = 0.0
        solver.opt.output_file = joinpath(tempname(), "missing", "log.txt") # a log file that cannot be opened
        @test_throws SystemError MadNLP.reset!(solver)
        @test unchanged()
        solver.opt.output_file = ""
        # inconsistent bounds, at construction as in reset!
        inconsistent = MadNLPTests.DenseDummyQP(zeros(4); m = 2)
        inconsistent.meta.lcon[2] = 2.0
        @test_throws "bounds of constraint 2 are inconsistent" MadNLPSolver(inconsistent; print_level = MadNLP.ERROR)
        # an inconsistent bound
        nlp.meta.lvar[1], nlp.meta.uvar[1] = 1.0, 0.5
        @test_throws "bounds of variable 1 are inconsistent" MadNLP.reset!(solver)
        @test unchanged()
        @test MadNLP.reset!(solver; check_structure = false) === solver
        nlp.meta.lvar[1], nlp.meta.uvar[1] = 0.0, Inf
        # in the inner model of a wrapper model inside a model barrier
        wrapped = _solver(MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, nlp)))
        nlp.meta.ucon[1] = 0.1
        @test_throws "which constraints are equalities" MadNLP.reset!(wrapped)
        nlp.meta.ucon[1] = 0.0
        # the sparsity pattern, with the same number of nonzeros: the Jacobian's entries in another order
        sparse_kkt = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem)
        for treatment in (MadNLP.MakeParameter, MadNLP.RelaxBound), (rows, cols) in ((:jrows, :jcols), (:hrows, :hcols))
            qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
            s = _solver(qp; sparse_kkt..., fixed_variable_treatment = treatment)
            reverse!(getfield(qp, rows))
            reverse!(getfield(qp, cols))
            @test_throws "sparsity pattern" MadNLP.reset!(s)
        end
        # under MakeParameter, which drops the entries of the fixed variables x₇ and x₈: one of them
        # becomes an entry of x₁, and the kept entries are unchanged
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8])
        s = _solver(qp; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter)
        jcol = qp.jcols[end]
        qp.jcols[end] = 1
        @test_throws "sparsity pattern" MadNLP.reset!(s)
        qp.jcols[end] = jcol
        # a free variable and a fixed one whose bounds become inconsistent (l > u, an infinite bound
        # on the wrong side, or NaN), and a constraint; l above u by less than the relaxation of the
        # bounds is accepted
        for (v, w, i) in ((qp.meta.lvar, qp.meta.uvar, 1), (qp.meta.lvar, qp.meta.uvar, 7), (qp.meta.lcon, qp.meta.ucon, 2)),
                (lnew, unew) in ((2.0, 1.5), (NaN, 1.5), (Inf, Inf), (-Inf, -Inf))
            l, u = v[i], w[i]
            v[i], w[i] = lnew, unew
            @test_throws "bounds of $(v === qp.meta.lvar ? "variable" : "constraint") $i are inconsistent" MadNLP.reset!(s)
            v[i], w[i] = l, u
        end
        l, u = qp.meta.lvar[1], qp.meta.uvar[1]
        qp.meta.lvar[1], qp.meta.uvar[1] = 0.5 + 1.0e-9, 0.5
        @test MadNLP.reset!(s) === s
        qp.meta.lvar[1], qp.meta.uvar[1] = l, u
        # under RelaxBound and RelaxEquality, and under HoldFixed and HoldEquality, which variables are
        # fixed and which constraints are equalities are bound values: x₇ becomes free, x₁ fixed, an
        # equality a range and a range an equality, and the reset solver solves as a new one would
        treatments = (;
            default = sparse_kkt,
            relaxed = (; sparse_kkt..., fixed_variable_treatment = MadNLP.RelaxBound, equality_treatment = MadNLP.RelaxEquality),
            held = (; sparse_kkt..., fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality),
            held_scaled = (;
                sparse_kkt..., kkt_system = MadNLP.ScaledSparseKKTSystem,
                fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
            ),
            held_eliminated = (;
                sparse_kkt..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem},
                fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
            ),
            held_eliminated_scaled = (;
                sparse_kkt..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.ScaledSparseKKTSystem},
                fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
            ),
        )
        for check in keys(treatments)
            options = treatments[check]
            qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8], equality_cons = [1])
            s = _solved(qp; options...)
            qp.meta.lvar[7] = 0.0
            qp.meta.lvar[1] = qp.meta.uvar[1] = 0.5
            qp.meta.ucon[1] = 1.0
            qp.meta.ucon[2] = 0.0
            if check == :default
                @test_throws "which variables are fixed" MadNLP.reset!(s)
                continue
            end
            MadNLP.initialize!(MadNLP.reset!(s))
            new_solver = _solver(qp; options...)
            MadNLP.initialize!(new_solver)
            @test _state_diff(s, new_solver; skip = _ITERATION_SCRATCH) == String[]
            @test MadNLP.get_ind_fixed(s) == [1, 8]
            # held, without bounds: x₁ and x₈, and the slack of row 2
            if startswith(string(check), "held")
                cb = MadNLP.get_cb(s)
                @test findall(iszero, MadNLP._keep_slacks(cb)) == [2] && 1 ∉ cb.ind_lb && 8 ∉ cb.ind_lb && 7 ∈ cb.ind_lb
                @test MadNLP.variable(MadNLP.get_x(s))[[1, 8]] == qp.meta.lvar[[1, 8]]
            end
            again = MadNLP.solve!(MadNLP.reset!(s))
            new_solver = _solver(qp; options...)
            @test _same_solve(again, MadNLP.solve!(new_solver))
            @test _state_diff(s, new_solver) == String[]
            @test again.status == MadNLP.SOLVE_SUCCEEDED && isapprox(again.solution[[1, 7]], [0.5, 0.0]; atol = 1.0e-6)
            # held: exactly at the fixed values, and the new equality to the tolerance
            if startswith(string(check), "held")
                @test again.solution[[1, 8]] == qp.meta.lvar[[1, 8]]
                @test isapprox(again.constraints[2], qp.meta.ucon[2]; atol = 1.0e-8)
            end
        end
        # the dimensions (also a variable more and a constraint less), and the numbers of nonzeros
        circ = CircQP(1.0)
        s = _solver(circ)
        for meta in (_circ_meta(1.0; nvar = 4), _circ_meta(1.0; nvar = 4, ncon = 1))
            circ.meta = meta
            @test_throws "numbers of variables or constraints" MadNLP.reset!(s)
        end
        circ.meta = _circ_meta(1.0; nnzh = 4)
        @test_throws "numbers of nonzeros" MadNLP.reset!(s)
        circ.meta = _circ_meta(1.0; nnzj = 6)
        @test_throws "numbers of nonzeros" MadNLP.reset!(s)
        # a wrapper whose inner model changed before the solver was built from the wrapper's data
        nlp = WarmPirnayModel([4.5, 1.0])
        wrapper = MadNLP.SparseWrapperModel(Array, nlp)
        nlp.meta.ucon[1] = 0.1
        @test_throws "which constraints are equalities" MadNLP.reset!(_solver(wrapper))
    end
    @testset "reset!: which bounds are finite may change ($name)" for (name, options) in pairs(
            (;
                sparse = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem),
                scaled = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.ScaledSparseKKTSystem),
                unreduced = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseUnreducedKKTSystem),
                condensed = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseCondensedKKTSystem, equality_treatment = MadNLP.RelaxEquality),
                dense = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
                dense_condensed = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseCondensedKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
                eliminated = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem}),
                eliminated_unreduced = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseUnreducedKKTSystem}),
                eliminated_dense = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.DenseKKTSystem}, linear_solver = MadNLP.LapackCPUSolver),
                held_unreduced = (;
                    callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseUnreducedKKTSystem,
                    fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
                ),
            )
        )
        qp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [8], equality_cons = [1])
        s = _solved(qp; options...)
        # bounds dropped: an upper, a lower, both of x₅, one side of a range and both of another, which
        # switches that constraint off as CasADi does, then given back
        dropped = ((qp.meta.uvar, 2, Inf), (qp.meta.lvar, 3, -Inf), (qp.meta.lvar, 5, -Inf), (qp.meta.uvar, 5, Inf), (qp.meta.lcon, 2, -Inf), (qp.meta.ucon, 3, Inf), (qp.meta.lcon, 3, -Inf))
        old = [v[i] for (v, i, _) in dropped]
        for values in ([value for (_, _, value) in dropped], old)
            for ((v, i, _), value) in zip(dropped, values)
                v[i] = value
            end
            MadNLP.initialize!(MadNLP.reset!(s))
            new_solver = _solver(qp; options...)
            MadNLP.initialize!(new_solver)
            @test _state_diff(s, new_solver; skip = _ITERATION_SCRATCH) == String[]
            again = MadNLP.solve!(MadNLP.reset!(s))
            new_solver = _solver(qp; options...)
            @test _same_solve(again, MadNLP.solve!(new_solver))
            @test _state_diff(s, new_solver) == String[]
            @test again.status == MadNLP.SOLVE_SUCCEEDED
        end
    end

    @testset "reset!(solver; rescale = false) keeps the scaling ($name)" for (name, options) in pairs(
            (;
                sparse = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem),
                parameter = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem, fixed_variable_treatment = MadNLP.MakeParameter),
                held = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem, fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality),
                dense = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
            )
        )
        # a small gradient bound, so that the scales differ from one and depend on the starting point
        options = (; options..., nlp_scaling_max_gradient = 1.0e-2)
        qp = MadNLPTests.DenseDummyQP(zeros(10); m = 4, fixed_variables = [9], equality_cons = [1])
        scales(s) = (MadNLP.get_cb(s).obj_scale[], copy(MadNLP.get_cb(s).con_scale))
        s = _solved(qp; options...)
        first = scales(s)
        @test first[1] < 1 && any(<(1), first[2])
        # the same model: as a new solver
        kept = MadNLP.solve!(MadNLP.reset!(s; rescale = false))
        @test scales(s) == first && _same_solve(kept, MadNLP.solve!(_solver(qp; options...)))
        # from another starting point, at which a new solver computes other scales: those of the last
        # solve, and the same solution up to the tolerance, which the scaling changes
        qp.meta.x0 .= 0.7
        kept = MadNLP.solve!(MadNLP.reset!(s; rescale = false))
        @test kept.status == MadNLP.SOLVE_SUCCEEDED && scales(s) == first
        fresh = MadNLP.solve!(_solver(qp; options...))
        @test isapprox(kept.objective, fresh.objective; rtol = 1.0e-5)
        # rescaled, as a new solver
        rescaled = MadNLP.solve!(MadNLP.reset!(s))
        @test scales(s) != first && _same_solve(rescaled, fresh)
        # without scaling, the scales are one whatever was kept
        s.opt.nlp_scaling = false
        MadNLP.solve!(MadNLP.reset!(s; rescale = false))
        @test scales(s) == (1.0, ones(4))
        qp.meta.x0 .= 0.0
    end

    @testset "a constraint with neither bound finite: its multiplier is zero ($name)" for (name, options) in pairs(
            (;
                sparse = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem),
                eliminated = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem}),
                eliminated_scaled = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.ScaledSparseKKTSystem}),
                eliminated_unreduced = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseUnreducedKKTSystem}),
                eliminated_dense = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.DenseKKTSystem}, linear_solver = MadNLP.LapackCPUSolver),
            )
        )
        qp = MadNLPTests.DenseDummyQP(zeros(10); m = 4, fixed_variables = [9], equality_cons = [1])
        qp.meta.lcon[3], qp.meta.ucon[3] = -Inf, Inf
        reference = MadNLP.solve!(_solver(qp; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem))
        s = _solver(qp; options...)
        result = MadNLP.solve!(s)
        @test result.status == MadNLP.SOLVE_SUCCEEDED && result.iter == reference.iter
        @test result.solution ≈ reference.solution && result.multipliers ≈ reference.multipliers
        @test result.multipliers[3] == 0
        # as many factorizations as iterations, plus the initial one: no refinement or inertia retries
        @test MadNLP.get_cnt(s).factorization_cnt == result.iter + 1
        # a given multiplier of it is ignored
        qp.meta.y0 .= 1.0
        given = MadNLP.solve!(_solver(qp; options..., dual_initialized = true))
        @test given.status == MadNLP.SOLVE_SUCCEEDED && given.multipliers[3] == 0
        qp.meta.y0 .= 0.0
    end

    @testset "reset!: a wrapper model, inside a model barrier, reads the inner model's current data" begin
        wrap(nlp) = MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, nlp))
        nlp = CircQP(1.0)
        options = (; dual_initialized = true)                # the initial multipliers are read from y0
        solver = _solved(wrap(nlp); options...)
        nlp.meta.lcon[2] = nlp.meta.ucon[2] = 0.5     # the right-hand side of an equality
        nlp.meta.ucon[1] = 2.0
        nlp.meta.x0 .= 0.3
        nlp.meta.y0 .= [0.1, -0.2]
        nlp.meta.lvar[3] = -5.0
        nlp.meta.uvar[1] = 1.0
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test _same_solve(again, MadNLP.solve!(_solver(wrap(nlp); options...)))
        @test again.solution[1] ≈ 1.0                  # at the new bound
    end
    @testset "reset!: the output, log file, garbage collector and time limit, as at construction" begin
        file = tempname()
        solver = _solved(WarmPirnayModel([4.5, 1.0]); output_file = file, disable_garbage_collector = true)
        MadNLP.get_output(solver)[:a] = 1
        t = MadNLP._now()
        MadNLP.reset!(solver)
        @test isempty(MadNLP.get_output(solver)) && MadNLP.get_cnt(solver).start_time >= t
        @test isopen(MadNLP.get_logger(solver).file)
        @test !GC.enable(true)                 # disabled again (enabled here for the other tests)
        MadNLP.solve!(solver)
        @test count(contains("EXIT"), eachline(file)) == 1
    end
    @testset "reset!: every variable fixed, so that there is nothing to solve" begin
        options = (;
            callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem, linear_solver = MadNLP.UmfpackSolver,
            fixed_variable_treatment = MadNLP.MakeParameter,
        )
        qp = MadNLPTests.DenseDummyQP(zeros(2); m = 0, fixed_variables = [1, 2])
        solver = _solved(qp; options...)
        qp.meta.lvar .= qp.meta.uvar .= [0.5, -0.5]
        again = MadNLP.solve!(MadNLP.reset!(solver))
        @test again.solution == [0.5, -0.5] && _same_solve(again, MadNLP.solve!(_solver(qp; options...)))
    end
    @testset "reset!: a solve that stops at the starting point reports what a new solver does" begin
        nlp = WarmPirnayModel([4.5, 1.0])
        solver = _solved(nlp)
        nlp.θ[2] = NaN                                  # a Jacobian entry
        new_solver = _solver(nlp)
        again, fresh = MadNLP.solve!(MadNLP.reset!(solver)), MadNLP.solve!(new_solver)
        @test again.status == fresh.status == MadNLP.INVALID_NUMBER_JACOBIAN && again.objective == fresh.objective
        # the whole state, except the constraint values, which a new solver holds uninitialized
        @test _state_diff(solver, new_solver; skip = (_ITERATION_SCRATCH..., :c, :c_slk)) == String[]
    end
    @testset "reset!: without reset!, a second solve keeps the objective sense of the first" begin
        nlp = CircQP(1.0)
        solver = _solved(nlp)
        nlp.meta = _circ_meta(1.0; minimize = false)
        stats = MadNLP.solve!(solver)
        @test stats.objective ≈ NLPModels.obj(nlp, stats.solution) < 2    # the minimum, about 1.88, with its sign
    end
    # Each case: the model, options, expected status, a check that the solve took the intended path,
    # a change to a new instance, and a check of its solve.
    sparse_kkt = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem)
    new_θ!(nlp) = (nlp.θ .= [4.8, 1.2])
    # a maximum (about 11.3; the minimum is about 1.88), reported with its sign
    maximized(nlp, stats) = stats.objective ≈ NLPModels.obj(nlp, stats.solution) && stats.objective >= 2
    @testset "reset!: a reused solver repeats a new solver's solve ($(case.name))" for case in [
            (; name = "Pirnay", nlp = WarmPirnayModel([4.5, 1.0]), change! = new_θ!),
            (;
                name = "Pirnay, ShiftedPreset (Krylov iterator)", nlp = WarmPirnayModel([4.5, 1.0]), options = (; preset = MadNLP.ShiftedPreset),
                ran = solver -> hasproperty(MadNLP.get_iterator(solver), :op), change! = new_θ!,
            ),
            (;
                name = "Pirnay, dense, scales ≠ 1", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (;
                    callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
                    nlp_scaling_max_gradient = 0.1,
                ),
                ran = solver -> MadNLP.get_cb(solver).con_scale[3] != 1, change! = new_θ!,     # the inequality's scale
            ),
            (;
                name = "infeasible, watchdog", nlp = CircQP(-1.0),
                options = (; watchdog_shortened_iter_trigger = 1, intermediate_callback = WatchdogSeen(Ref(false))),
                status = MadNLP.INFEASIBLE_PROBLEM_DETECTED, ran = solver -> MadNLP.get_intermediate_callback(solver).seen[],
                change! = nlp -> (nlp.meta.ucon[1] = 1.0),
            ),
            (;
                name = "QP with fixed variables (MakeParameter)", nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8]),
                options = (; sparse_kkt..., fixed_variable_treatment = MadNLP.MakeParameter), change! = nlp -> (nlp.meta.lvar[7] = nlp.meta.uvar[7] = 0.25),
            ),
            (;
                name = "Pirnay, sparse, scales ≠ 1", nlp = WarmPirnayModel([4.5, 1.0]), options = (; sparse_kkt..., nlp_scaling_max_gradient = 0.1),
                ran = solver -> MadNLP.get_cb(solver).con_scale[3] != 1, change! = new_θ!,
            ),
            (; name = "Pirnay, inertia-free", nlp = WarmPirnayModel([4.5, 1.0]), options = (; inertia_correction_method = MadNLP.InertiaFree), change! = new_θ!),
            (; name = "Pirnay, LOQO barrier", nlp = WarmPirnayModel([4.5, 1.0]), options = (; barrier = MadNLP.LOQOUpdate{Float64}()), change! = new_θ!),
            (;
                name = "Pirnay, dense condensed", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseCondensedKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
                change! = new_θ!,
            ),
            (;
                name = "Pirnay, unreduced KKT system", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (; sparse_kkt..., kkt_system = MadNLP.SparseUnreducedKKTSystem), change! = new_θ!,
            ),
            (;
                name = "Pirnay, scaled KKT system", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (; sparse_kkt..., kkt_system = MadNLP.ScaledSparseKKTSystem), change! = new_θ!,
            ),
            (;
                name = "Pirnay, LDLFactorizations, AMD ordering, Jacobi scaling, shifts", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (;
                    sparse_kkt..., linear_solver = MadNLP.LDLSolver, kkt_ordering = MadNLP.AMDOrdering(), kkt_scaler = MadNLP.JacobiScaler(),
                    primal_shift = 1.0e-10, dual_shift = 1.0e-10,
                ),
                change! = new_θ!,
            ),
            (;
                name = "Pirnay, condensed, CHOLMOD", nlp = WarmPirnayModel([4.5, 1.0]),
                options = (; kkt_system = MadNLP.SparseCondensedKKTSystem, linear_solver = MadNLP.CHOLMODSolver),
                change! = new_θ!,
            ),
            (;
                name = "QP with fixed variables (RelaxBound), equalities relaxed", nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8]),
                options = (; sparse_kkt..., fixed_variable_treatment = MadNLP.RelaxBound, equality_treatment = MadNLP.RelaxEquality),
                change! = nlp -> (nlp.meta.lvar[7] = nlp.meta.uvar[7] = 0.25),
            ),
            (;
                name = "QP with fixed variables and equalities held (HoldFixed, HoldEquality)",
                nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8], equality_cons = [1]),
                options = (; sparse_kkt..., fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality),
                change! = _hold_change!,
            ),
            (;
                name = "QP, held, ShiftedPreset (Krylov iterator, slack reset)",
                nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8], equality_cons = [1]),
                options = (;
                    sparse_kkt..., preset = MadNLP.ShiftedPreset,
                    fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
                ),
                ran = solver -> hasproperty(MadNLP.get_iterator(solver), :op), change! = _hold_change!,
            ),
            (;
                name = "QP, held, inertia-free",
                nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8], equality_cons = [1]),
                options = (;
                    sparse_kkt..., inertia_correction_method = MadNLP.InertiaFree,
                    fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality,
                ),
                change! = _hold_change!,
            ),
            (;
                name = "QP, fixed variables held, dense",
                nlp = MadNLPTests.DenseDummyQP(zeros(8); m = 3, fixed_variables = [7, 8], equality_cons = [1]),
                options = (;
                    callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
                    fixed_variable_treatment = MadNLP.HoldFixed,
                ),
                change! = nlp -> (nlp.meta.lvar[7] = 0.0; nlp.meta.lvar[1] = nlp.meta.uvar[1] = 0.5),
            ),
            (;
                name = "nonconvex, equalities, CondensedPreset", nlp = NonconvexEqQP(), options = (; preset = MadNLP.CondensedPreset),
                ran = solver -> MadNLP.get_kkt(solver).eq_shift.step >= 0,    # the equality shift was retried
                change! = nlp -> (nlp.meta.lcon[1] = nlp.meta.ucon[1] = 0.6),
            ),
            (;
                name = "QP, BFGS", nlp = MadNLPTests.DenseDummyQP(zeros(10); m = 5),
                options = (;
                    kkt_system = MadNLP.DenseKKTSystem, hessian_approximation = MadNLP.BFGS, linear_solver = MadNLP.LapackCPUSolver,
                    nlp_scaling_max_gradient = 0.1,
                ),
                ran = solver -> MadNLP.get_cb(solver).obj_scale[] != 1, change! = nlp -> (nlp.meta.ucon[1] = 0.9),
            ),
            (;
                name = "HS15, L-BFGS", nlp = MadNLPTests.HS15NoHessianModel(), options = (; sparse_kkt..., hessian_approximation = MadNLP.CompactLBFGS),
                change! = nlp -> (nlp.meta.lcon[1] = 1.1),
            ),
            (;
                name = "two-stage QP, Schur complement", nlp = _twostage(),
                options = (;
                    kkt_system = MadNLP.SchurComplementKKTSystem, linear_solver = MadNLP.LapackCPUSolver,
                    kkt_options = MadNLPTests.schur_opts(; ns = 3, nv = 1, nd = 1, nc = 1),
                ),
                change! = nlp -> (nlp.meta.lcon .= nlp.meta.ucon .= 0.5),
            ),
            (;
                name = "infeasible, restoration and the feasibility fallback", nlp = CircQP(-1.0),
                status = MadNLP.INFEASIBLE_PROBLEM_DETECTED, ran = solver -> MadNLP.get_RR(solver).n_rescues > 0,
                change! = nlp -> (nlp.meta.ucon[1] = 1.0),
            ),
            (;
                name = "a new objective sense, through a wrapper model and a model barrier", nlp = MadNLP.ModelBarrier(MadNLP.SparseWrapperModel(Array, CircQP(1.0))),
                change! = nlp -> (nlp.inner.inner.meta = _circ_meta(1.0; minimize = false)), solved = maximized,
            ),
        ]
        nlp, options = case.nlp, get(case, :options, (;))
        reference = _solver(nlp; options...)
        @test MadNLP.solve!(reference).status == get(case, :status, MadNLP.SOLVE_SUCCEEDED)
        @test get(case, :ran, Returns(true))(reference)
        solver = _perturb!(_solved(nlp; options...))
        # the whole state right after the next initialization, field by field
        used = _perturb!(_solved(nlp; options...))
        MadNLP.initialize!(MadNLP.reset!(used))
        unused = _solver(nlp; options...)
        MadNLP.initialize!(unused)
        @test _state_diff(used, unused; skip = _ITERATION_SCRATCH) == String[]
        # and after the solve, scratch space included
        MadNLP.solve!(MadNLP.reset!(solver))
        @test _state_diff(solver, reference) == String[]
        # after solving another instance, the new instance's state and solve: a model changed in place
        # gives the state a new solver built for it would have (bounds relaxed and pushed, slacks,
        # scaling, fixed variables), field by field, right after initialization and after the solve
        case.change!(nlp)
        MadNLP.initialize!(MadNLP.reset!(used))
        unused = _solver(nlp; options...)
        MadNLP.initialize!(unused)
        @test _state_diff(used, unused; skip = _ITERATION_SCRATCH) == String[]
        again = MadNLP.solve!(MadNLP.reset!(solver))
        reference = _solver(nlp; options...)
        @test _same_solve(again, MadNLP.solve!(reference))
        # a restoration phase that an earlier instance entered stays allocated for reuse
        @test _state_diff(solver, reference; skip = MadNLP.get_RR(reference) === nothing ? (:RR,) : ()) == String[]
        @test get(case, :solved, Returns(true))(nlp, again)
    end
end

@testset "HoldFixed and HoldEquality solve as MakeParameter and EnforceEquality" begin
    qp() = MadNLPTests.DenseDummyQP(zeros(10); m = 4, fixed_variables = [3, 9], equality_cons = [1, 3])
    sparse = (; callback = MadNLP.SparseCallback, kkt_system = MadNLP.SparseKKTSystem)
    dense = (; callback = MadNLP.DenseCallback, linear_solver = MadNLP.LapackCPUSolver)
    # each against the same options with MakeParameter, and EnforceEquality unless the equalities are relaxed
    for (options, treatments) in [
                (sparse, [(MadNLP.HoldFixed, MadNLP.EnforceEquality), (MadNLP.MakeParameter, MadNLP.HoldEquality), (MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.ScaledSparseKKTSystem), [(MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem}), [(MadNLP.HoldFixed, MadNLP.EnforceEquality), (MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.ScaledSparseKKTSystem}), [(MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.SparseUnreducedKKTSystem), [(MadNLP.HoldFixed, MadNLP.EnforceEquality), (MadNLP.MakeParameter, MadNLP.HoldEquality), (MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseUnreducedKKTSystem}), [(MadNLP.HoldFixed, MadNLP.EnforceEquality), (MadNLP.MakeParameter, MadNLP.HoldEquality), (MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; sparse..., kkt_system = MadNLP.SparseCondensedKKTSystem), [(MadNLP.HoldFixed, MadNLP.RelaxEquality)]),
                ((; dense..., kkt_system = MadNLP.DenseKKTSystem), [(MadNLP.HoldFixed, MadNLP.EnforceEquality)]),
                ((; dense..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.DenseKKTSystem}), [(MadNLP.HoldFixed, MadNLP.EnforceEquality), (MadNLP.MakeParameter, MadNLP.HoldEquality), (MadNLP.HoldFixed, MadNLP.HoldEquality)]),
                ((; dense..., kkt_system = MadNLP.DenseCondensedKKTSystem), [(MadNLP.HoldFixed, MadNLP.EnforceEquality)]),
                ((; sparse..., preset = MadNLP.ShiftedPreset), [(MadNLP.HoldFixed, MadNLP.HoldEquality)]),
            ], (fixed, equality) in treatments
        solve(fixed, equality) = madnlp(qp(); print_level = MadNLP.ERROR, options..., fixed_variable_treatment = fixed, equality_treatment = equality)
        reference = solve(MadNLP.MakeParameter, equality == MadNLP.RelaxEquality ? equality : MadNLP.EnforceEquality)
        result = solve(fixed, equality)
        @test result.status == reference.status == MadNLP.SOLVE_SUCCEEDED
        # the shifted preset's iterates differ with the slacks: at the bounds, by the barrier's order
        @test isapprox(result.solution, reference.solution; atol = haskey(options, :preset) ? 1.0e-6 : 1.0e-8)
        # the multipliers of the bounds of the fixed variables recovered as from MakeParameter: the
        # stationarity of the Lagrangian
        nlp = qp()
        g, jtv = zeros(10), zeros(10)
        NLPModels.grad!(nlp, result.solution, g)
        NLPModels.jtprod!(nlp, result.solution, result.multipliers, jtv)
        @test norm(g .+ jtv .- result.multipliers_L .+ result.multipliers_U, Inf) <= 1.0e-8
        # the active constraints and bounds (11 on 10 variables) do not determine the multipliers:
        # the shifted preset's iterates, which differ with the slacks, end at others
        if !haskey(options, :preset)
            @test isapprox(result.multipliers, reference.multipliers; atol = 1.0e-9)
            @test isapprox(result.multipliers_L, reference.multipliers_L; atol = 1.0e-9)
            @test isapprox(result.multipliers_U, reference.multipliers_U; atol = 1.0e-9)
        end
        fixed == MadNLP.HoldFixed && @test result.solution[[3, 9]] == nlp.meta.lvar[[3, 9]]
        # held, the slacks are exact, and the equalities hold to the tolerance
        equality == MadNLP.HoldEquality && @test isapprox(result.constraints[[1, 3]], zeros(2); atol = 1.0e-8)
    end
    # the KKT systems that cannot hold variables or slacks
    @test_throws "HoldEquality is not supported" MadNLPSolver(qp(); sparse..., kkt_system = MadNLP.SparseCondensedKKTSystem, equality_treatment = MadNLP.HoldEquality)
    @test_throws "HoldEquality is not supported" MadNLPSolver(qp(); dense..., kkt_system = MadNLP.DenseKKTSystem, equality_treatment = MadNLP.HoldEquality)
    # reset! after a change of which variables are fixed and which constraints are equalities: x₃
    # freed, x₁ fixed, row 1 a range and row 2 an equality, on the same matrix pattern
    change!(nlp) = (nlp.meta.lvar[3] = 0.0; nlp.meta.lvar[1] = nlp.meta.uvar[1] = 0.5; nlp.meta.ucon[1] = 1.0; nlp.meta.ucon[2] = 0.0)
    for kkt_system in (MadNLP.SparseKKTSystem, MadNLP.SparseUnreducedKKTSystem, MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseUnreducedKKTSystem})
        held = (; print_level = MadNLP.ERROR, sparse..., kkt_system, fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality)
        nlp = qp()
        solver = MadNLPSolver(nlp; held...)
        MadNLP.solve!(solver)
        nnz_before = SparseArrays.nnz(MadNLP.get_kkt(MadNLP.get_kkt(solver)))
        change!(nlp)
        again = MadNLP.solve!(MadNLP.reset!(solver))
        fresh = madnlp(nlp; held...)
        @test SparseArrays.nnz(MadNLP.get_kkt(MadNLP.get_kkt(solver))) == nnz_before
        @test again.status == fresh.status == MadNLP.SOLVE_SUCCEEDED && again.iter == fresh.iter
        @test again.solution ≈ fresh.solution atol = 1.0e-10
        @test again.multipliers ≈ fresh.multipliers atol = 1.0e-10
        @test again.solution[[1, 9]] == nlp.meta.lvar[[1, 9]]
    end
    # reset! refills the index sets in place: without allocating on the CPU
    nlp = qp()
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, sparse..., fixed_variable_treatment = MadNLP.HoldFixed, equality_treatment = MadNLP.HoldEquality)
    cb = MadNLP.get_cb(solver)
    MadNLP._update_bounds!(cb)
    nlp.meta.lvar[3] = 0.0
    nlp.meta.ucon[1] = 1.0
    @test (@allocated MadNLP._update_bounds!(cb)) == 0
    @test cb.ind_fixed == [9] && findall(iszero, MadNLP._keep_slacks(cb)) == [3] && 3 ∈ cb.ind_lb && 10 + 1 ∈ cb.ind_ub
    # the slack-eliminated system keeps the held slacks uncoupled through `initialize!`, as on the
    # return from the restoration phase
    eliminated = (; sparse..., kkt_system = MadNLP.SlackEliminatedKKTSystem{MadNLP.SparseKKTSystem})
    solver = MadNLPSolver(qp(); print_level = MadNLP.ERROR, eliminated..., equality_treatment = MadNLP.HoldEquality)
    MadNLP.solve!(solver)
    kkt = MadNLP.get_kkt(solver)
    MadNLP.initialize!(kkt)
    @test kkt.coupling == .-MadNLP._keep_slacks(MadNLP.get_cb(solver)) && any(iszero, kkt.coupling)
end

# min ½ ‖x − 1‖²  s.t.  x₁ + x₂ = b,  x free. At x = (1, 1) with y = 0, as after a solve in which the
# equality was inactive (b = 2), the Lagrangian is stationary and there is no bound, so only the
# equality's violation |2 − b| stops the solve from ending there.
struct ShiftedEqualityQP <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
ShiftedEqualityQP(b) = ShiftedEqualityQP(
    NLPModels.NLPModelMeta(2; ncon = 1, nnzj = 2, nnzh = 2, x0 = [1.0, 1.0], y0 = [0.0], lcon = [b], ucon = [b]),
    NLPModels.Counters(),
)
NLPModels.obj(::ShiftedEqualityQP, x::AbstractVector) = sum(abs2, x .- 1) / 2
NLPModels.grad!(::ShiftedEqualityQP, x::AbstractVector, g::AbstractVector) = (g .= x .- 1; g)
NLPModels.cons!(::ShiftedEqualityQP, x::AbstractVector, c::AbstractVector) = (c[1] = x[1] + x[2]; c)
NLPModels.jac_structure!(::ShiftedEqualityQP, I::AbstractVector, J::AbstractVector) = (I .= 1; J .= [1, 2]; (I, J))
NLPModels.jac_coord!(::ShiftedEqualityQP, x::AbstractVector, J::AbstractVector) = (J .= 1.0; J)
NLPModels.hess_structure!(::ShiftedEqualityQP, I::AbstractVector, J::AbstractVector) = (I .= [1, 2]; J .= [1, 2]; (I, J))
NLPModels.hess_coord!(::ShiftedEqualityQP, x, y, H::AbstractVector; obj_weight = 1.0) = (H .= obj_weight; H)

@testset "HoldEquality: a violated equality with a zero multiplier stops no solve ($kkt_system)" for kkt_system in
    (MadNLP.SparseKKTSystem, MadNLP.SparseUnreducedKKTSystem)
    held = (; print_level = MadNLP.ERROR, kkt_system, equality_treatment = MadNLP.HoldEquality, dual_initialized = true)
    result = madnlp(ShiftedEqualityQP(3.0); held...)
    @test result.status == MadNLP.SOLVE_SUCCEEDED && result.iter > 0
    @test result.solution ≈ [1.5, 1.5] atol = 1.0e-8
    # a reused solver, from the solution of b = 2 (inactive equality, y = 0) to b = 3
    nlp = ShiftedEqualityQP(2.0)
    solver = MadNLPSolver(nlp; held...)
    first = MadNLP.solve!(solver)
    @test first.status == MadNLP.SOLVE_SUCCEEDED && first.multipliers == [0.0]
    nlp.meta.lcon[1] = nlp.meta.ucon[1] = 3.0
    nlp.meta.x0 .= first.solution
    nlp.meta.y0 .= first.multipliers
    again = MadNLP.solve!(MadNLP.reset!(solver))
    @test again.status == MadNLP.SOLVE_SUCCEEDED && again.iter > 0
    @test again.solution ≈ [1.5, 1.5] atol = 1.0e-8
end
