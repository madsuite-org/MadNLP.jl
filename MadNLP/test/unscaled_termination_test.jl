# The unscaled termination test, as in Ipopt.

# min (x - 2)^2  s.t.  a (x^2 - 1) = 0,  lvar <= x.
struct ScaledCircleModel{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    a::T
end
function ScaledCircleModel(; a = 1e6, x0 = [3.0], lvar = [-Inf])
    meta = NLPModels.NLPModelMeta(
        1; ncon = 1, nnzj = 1, nnzh = 1, x0 = x0, lvar = lvar, uvar = [Inf],
        lcon = [0.0], ucon = [0.0],
    )
    return ScaledCircleModel(meta, NLPModels.Counters(), a)
end
NLPModels.obj(::ScaledCircleModel, x::AbstractVector) = (x[1] - 2)^2
NLPModels.grad!(::ScaledCircleModel, x::AbstractVector, g::AbstractVector) = (g[1] = 2 * (x[1] - 2); g)
NLPModels.cons!(m::ScaledCircleModel, x::AbstractVector, c::AbstractVector) = (c[1] = m.a * (x[1]^2 - 1); c)
NLPModels.jac_structure!(::ScaledCircleModel, I::AbstractVector{T}, J::AbstractVector{T}) where T = (I .= 1; J .= 1; (I, J))
NLPModels.jac_coord!(m::ScaledCircleModel, x::AbstractVector, J::AbstractVector) = (J[1] = 2 * m.a * x[1]; J)
NLPModels.hess_structure!(::ScaledCircleModel, I::AbstractVector{T}, J::AbstractVector{T}) where T = (I .= 1; J .= 1; (I, J))
function NLPModels.hess_coord!(m::ScaledCircleModel, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = 1.0)
    H[1] = 2 * obj_weight + 2 * m.a * y[1]
    return H
end

@testset "Termination checks the unscaled problem, $equality_treatment" for equality_treatment in (MadNLP.EnforceEquality, MadNLP.HoldEquality)
    # The constraint row is scaled by 100 / 6e6, so a loose scaled tolerance stops the solve
    # with an unscaled violation far above constr_viol_tol unless the unscaled test holds it.
    nlp = ScaledCircleModel()
    viol(stats) = abs(NLPModels.cons(nlp, stats.solution)[1])

    stats_scaled_only = madnlp(nlp; tol = 1e-1, constr_viol_tol = Inf, dual_inf_tol = Inf,
        compl_inf_tol = Inf, equality_treatment, print_level = MadNLP.ERROR
    )
    @test stats_scaled_only.status == MadNLP.SOLVE_SUCCEEDED
    @test viol(stats_scaled_only) > 1e-4

    stats = madnlp(nlp; tol = 1.0e-1, equality_treatment, print_level = MadNLP.ERROR)
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
    @test viol(stats) <= 1e-4
    @test stats.iter > stats_scaled_only.iter
end

@testset "Measures of the unscaled problem" begin
    # against their definitions: the last ns entries of x are the slacks of the rows ind_ineq
    m, nvar, ns = 30, 42, 12
    n = nvar + ns
    ind_ineq = collect(3:2:30)[1:ns]
    ind_eq = setdiff(1:m, ind_ineq)
    f, zl, zu, jacl = randn(n), rand(n), rand(n), randn(n)
    c, con_scale = randn(m), rand(m) .+ 0.01
    x, xl, xu = randn(n), fill(-Inf, n), fill(Inf, n)
    xl[(nvar + 1):n] .= -0.5 .- rand(ns)
    xu[(nvar + 1):n] .= 0.5 .+ rand(ns)
    v = MadNLP.MadCore.get_unscaled_values(f, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar)
    w = [j <= nvar ? 1.0 : con_scale[ind_ineq[j - nvar]] for j in 1:n]
    @test v.inf_du ≈ maximum(abs.(f .- zl .+ zu .+ jacl) .* w)
    g = c[ind_ineq] .+ x[(nvar + 1):n]
    bv = max.(xl[(nvar + 1):n] .- g, g .- xu[(nvar + 1):n], 0)
    @test any(>(0), bv)
    @test v.constr_viol ≈ max(maximum(abs.(c[ind_eq]) ./ con_scale[ind_eq]), maximum(bv ./ con_scale[ind_ineq]))
    # slacks held at the right-hand side of their row: |c|, without bounds
    keep = [isodd(k) ? 1.0 : 0.0 for k in 1:ns]
    held = findall(iszero, keep)
    xl[nvar .+ held] .= -Inf
    xu[nvar .+ held] .= Inf
    bv[held] .= abs.(c[ind_ineq[held]])
    v = MadNLP.MadCore.get_unscaled_values(f, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar, keep)
    @test v.constr_viol ≈ max(maximum(abs.(c[ind_eq]) ./ con_scale[ind_eq]), maximum(bv ./ con_scale[ind_ineq]))
end
