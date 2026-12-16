
# KKT system updates -------------------------------------------------------
# Set diagonal
function set_aug_diagonal!(kkt::AbstractKKTSystem)
    copyto!(kkt.pr_diag, kkt.reg)
    @inbounds(view(kkt.pr_diag, kkt.ind_lb)) .-= kkt.l_lower ./ kkt.l_diag
    @inbounds(view(kkt.pr_diag, kkt.ind_ub)) .-= kkt.u_lower ./ kkt.u_diag
    return
end

function set_aug_diagonal!(kkt::AbstractUnreducedKKTSystem{T}) where {T}
    copyto!(kkt.pr_diag, kkt.reg)
    # the rows of the infinite and held bounds: uncoupled, with -1 on the diagonal as the others
    # have a negative one
    fill!(kkt.l_lower_aug, zero(T))
    fill!(kkt.u_lower_aug, zero(T))
    fill!(kkt.l_diag_aug, -one(T))
    fill!(kkt.u_diag_aug, -one(T))
    @inbounds(view(kkt.l_lower_aug, kkt.ind_lb)) .= sqrt.(kkt.l_lower)
    @inbounds(view(kkt.u_lower_aug, kkt.ind_ub)) .= sqrt.(kkt.u_lower)
    @inbounds(view(kkt.l_diag_aug, kkt.ind_lb)) .= kkt.l_diag
    @inbounds(view(kkt.u_diag_aug, kkt.ind_ub)) .= kkt.u_diag
    return
end

function set_aug_diagonal!(kkt::ScaledSparseKKTSystem{T}) where T
    xlzu = kkt.buffer1
    xuzl = kkt.buffer2
    fill!(xlzu, zero(T))
    fill!(xuzl, zero(T))
    @views begin
        xlzu[kkt.ind_ub] .= kkt.u_lower    # zᵘ
        xlzu[kkt.ind_lb] .*= kkt.l_diag    # (X - Xˡ) zᵘ

        xuzl[kkt.ind_lb] .= kkt.l_lower    # zˡ
        xuzl[kkt.ind_ub] .*= kkt.u_diag    # (Xᵘ - X) zˡ

        kkt.pr_diag .= xlzu .+ xuzl

        fill!(kkt.scaling_factor, one(T))
        kkt.scaling_factor[kkt.ind_lb] .*= sqrt.(kkt.l_diag)
        kkt.scaling_factor[kkt.ind_ub] .*= sqrt.(kkt.u_diag)
    end
    # Scale regularization by scaling factor.
    kkt.pr_diag .+= kkt.reg .* kkt.scaling_factor.^2
    return
end


# Set RHS
function set_aug_rhs!(solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, c::AbstractVector, mu)
    px = primal(get_p(solver))
    x = primal(get_x(solver))
    f = primal(get_f(solver))
    xl = primal(get_xl(solver))
    xu = primal(get_xu(solver))
    zl = full(get_zl(solver))
    zu = full(get_zu(solver))
    py = dual(get_p(solver))
    pzl = dual_lb(get_p(solver))
    pzu = dual_ub(get_p(solver))

    px .= .-f .+ zl .- zu .- get_jacl(solver)
    py .= .-c
    pzl .= (get_xl_r(solver) .- get_x_lr(solver)) .* get_zl_r(solver) .+ mu
    pzu .= (get_xu_r(solver) .- get_x_ur(solver)) .* get_zu_r(solver) .- mu
    return
end

# solving KKT system
"""
    kktmul!(w, x, reg, du_diag, l_lower, u_lower, l_diag, u_diag, alpha, beta)

Add to `w` the contribution of the diagonal blocks of the unreduced KKT matrix to the
product with `x`. It completes the `mul!` of a KKT system, after the products with the
Hessian and the Jacobian.
"""
function kktmul! end

@inbounds function kktmul!(
    w::AbstractKKTVector,
    x::AbstractKKTVector,
    reg,
    du_diag,
    l_lower,
    u_lower,
    l_diag,
    u_diag,
    alpha,
    beta,
)
    primal(w) .+= alpha .* reg .* primal(x)
    dual(w) .+= alpha .* du_diag .* dual(x)
    w.xp_lr .-= alpha .* dual_lb(x)
    w.xp_ur .+= alpha .* dual_ub(x)
    dual_lb(w) .= beta .* dual_lb(w) .+ alpha .* (x.xp_lr .* l_lower .- dual_lb(x) .* l_diag)
    dual_ub(w) .= beta .* dual_ub(w) .+ alpha .* (x.xp_ur .* u_lower .+ dual_ub(x) .* u_diag)
    return
end

@inbounds function reduce_rhs!(
    xp_lr, wl, l_diag,
    xp_ur, wu, u_diag,
)
    xp_lr .-= wl ./ l_diag
    xp_ur .-= wu ./ u_diag
    return
end
function reduce_rhs!(kkt::AbstractKKTSystem, d::AbstractKKTVector)
    reduce_rhs!(
        d.xp_lr, dual_lb(d), kkt.l_diag,
        d.xp_ur, dual_ub(d), kkt.u_diag,
    )
end

# Finish
function finish_aug_solve!(kkt::AbstractKKTSystem, d::AbstractKKTVector)
    dlb = dual_lb(d)
    dub = dual_ub(d)
    dlb .= (.-dlb .+ kkt.l_lower .* d.xp_lr) ./ kkt.l_diag
    dub .= (  dub .- kkt.u_lower .* d.xp_ur) ./ kkt.u_diag
    return
end

function set_initial_bounds!(xl::AbstractVector{T}, xu::AbstractVector{T}, tol) where T
    # If `tol` is set to zero, keep the bounds unchanged.
    # An infinite bound stays as it is: relaxing it would compute `Inf * tol`, whose
    # derivative is `NaN` when `T` is a dual number (`Inf * 0`).
    if tol > zero(T)
        map!(
            x->isfinite(x) ? x - max(one(T), abs(x)) * tol : x,
            xl, xl
        )
        map!(
            x->isfinite(x) ? x + max(one(T), abs(x)) * tol : x,
            xu, xu
        )
    end
end

# Kernel functions ---------------------------------------------------------
is_valid(val::R) where R <: Real = !(isnan(val) || isinf(val))
is_valid(vec::AbstractArray) = isempty(vec) ? true : mapreduce(is_valid, &, vec)

@inline get_inf_pr(c::AbstractVector) = norm(c, Inf)

function get_inf_du(f, zl, zu, jacl, sd)
    inf_du = zero(eltype(f))
    for ii in eachindex(f)
        inf_du = max(inf_du, abs(f[ii]-zl[ii]+zu[ii]+jacl[ii]))
    end
    return inf_du / sd
end

function get_inf_compl(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu, sc)
    inf_compl = zero(eltype(x_lr))
    for ii in eachindex(x_lr)
        inf_compl = max(inf_compl, abs((x_lr[ii]-xl_r[ii])*zl_r[ii]-mu))
    end
    for ii in eachindex(xu_r)
        inf_compl = max(inf_compl, abs((xu_r[ii]-x_ur[ii])*zu_r[ii]-mu))
    end

    return inf_compl / sc
end

function get_average_complementarity(x_lr::AbstractVector{T}, xl_r::AbstractVector{T}, zl_r::AbstractVector{T},
                                     x_ur::AbstractVector{T}, xu_r::AbstractVector{T}, zu_r::AbstractVector{T}) where T
    n_lb, n_ub = length(x_lr), length(x_ur)
    # If the problem is unconstrained, average complementarity is 0
    if n_lb + n_ub == 0
        return zero(T)
    end
    cc_lb = dot(x_lr, zl_r) - dot(xl_r, zl_r)
    cc_ub = dot(xu_r, zu_r) - dot(x_ur, zu_r)
    return (cc_lb + cc_ub) / (n_lb + n_ub)
end
function get_average_complementarity(solver::AbstractMadNLPSolver)
    return get_average_complementarity(
        get_x_lr(solver), get_xl_r(solver), get_zl_r(solver),
        get_x_ur(solver), get_xu_r(solver), get_zu_r(solver),
    )
end

function get_min_complementarity(x_lr::AbstractVector{T}, xl_r::AbstractVector{T}, zl_r::AbstractVector{T},
                                 x_ur::AbstractVector{T}, xu_r::AbstractVector{T}, zu_r::AbstractVector{T}) where T
    min_comp = T(Inf)
    for ii in eachindex(x_lr)
        min_comp = min(min_comp, (x_lr[ii]-xl_r[ii])*zl_r[ii])
    end
    for ii in eachindex(xu_r)
        min_comp = min(min_comp, (xu_r[ii]-x_ur[ii])*zu_r[ii])
    end
    return min_comp
end

function get_min_complementarity(solver::AbstractMadNLPSolver)
    return get_min_complementarity(
        get_x_lr(solver), get_xl_r(solver), get_zl_r(solver),
        get_x_ur(solver), get_xu_r(solver), get_zu_r(solver),
    )
end

function get_alpha_max(
    x::AbstractVector{T},
    xl::AbstractVector{T},
    xu::AbstractVector{T},
    dx::AbstractVector{T},
    tau,
) where T
    alpha_max = one(T)
    for ii in eachindex(x)
        alpha_max = min(alpha_max,
                        dx[ii] < 0 ? (-x[ii]+xl[ii])*tau/dx[ii] : T(Inf),
                        dx[ii] > 0 ? (-x[ii]+xu[ii])*tau/dx[ii] : T(Inf),
                        )
    end
    return alpha_max
end

function get_alpha_z(
    zl_r::AbstractVector{T},
    zu_r::AbstractVector{T},
    dzl::AbstractVector{T},
    dzu::AbstractVector{T},
    tau,
)  where T
    alpha_z = one(T)
    for ii in eachindex(zl_r)
        alpha_z = min(alpha_z, dzl[ii] < 0 ? (-zl_r[ii])*tau/dzl[ii] : T(Inf))
    end
    for ii in eachindex(zu_r)
        alpha_z = min(alpha_z, dzu[ii] < 0 ? (-zu_r[ii])*tau/dzu[ii] : T(Inf))
    end
    return alpha_z
end

function initialize_variable(x::T, xl, xu, bound_push, bound_fac) where T
    if xl!=-T(Inf) && xu!=T(Inf)
        return min(
            xu-min(bound_push*max(1,abs(xu)), bound_fac*(xu-xl)),
            max(xl+min(bound_push*max(1,abs(xl)),bound_fac*(xu-xl)),x),
        )
    elseif xl!=-T(Inf) && xu==T(Inf)
        return max(xl+bound_push*max(1,abs(xl)), x)
    elseif xl==-T(Inf) && xu!=T(Inf)
        return min(xu-bound_push*max(1,abs(xu)), x)
    end
    return x
end

function initialize_variables!(x, xl, xu, bound_push, bound_fac)
    map!((x,l,u) -> initialize_variable(x,l,u, bound_push, bound_fac), x, x, xl, xu)
end

function adjust_boundary!(
    x_lr::AbstractVector{T},
    xl_r::AbstractVector{T},
    x_ur::AbstractVector{T},
    xu_r::AbstractVector{T},
    mu,
) where T
    c1 = eps(T)*mu
    c2 = eps(T)^T(3 / 4)
    map!(
        (x_lr, xl_r) -> (x_lr-xl_r < c1) ? (xl_r - c2*max(1,abs(x_lr))) : xl_r,
        xl_r, x_lr, xl_r
    )
    map!(
        (xu_r, x_ur) -> (xu_r-x_ur < c1) ? (xu_r + c2*max(1,abs(x_ur))) : xu_r,
        xu_r, xu_r, x_ur
    )
end

# Utility functions
function get_sd(l, zl_r, zu_r, s_max)
    return max(
        s_max,
        (norm(l, 1)+norm(zl_r, 1)+norm(zu_r, 1)) / max(1, (length(l)+length(zl_r)+length(zu_r))),
    ) / s_max
end
function get_sc(zl_r, zu_r, s_max)
    return max(
        s_max,
        (norm(zl_r,1)+norm(zu_r,1)) / max(1,length(zl_r)+length(zu_r)),
    ) / s_max
end

function get_mu(
    mu::T,
    mu_min,
    mu_linear_decrease_factor,
    mu_superlinear_decrease_power,
    tol,
    barrier_tol_factor,
) where {T}
    # As in Ipopt, μ does not go below min(tol, 1e-4) / (barrier_tol_factor + 1), the value
    # of the default mu_min.
    return max(
        mu_min,
        min(tol, T(1.0e-4)) / (barrier_tol_factor + one(T)),
        min(mu_linear_decrease_factor*mu, mu^mu_superlinear_decrease_power),
    )
end

@inline get_tau(mu, tau_min) = max(tau_min, 1-mu)

function reset_bound_dual!(
    z::AbstractVector{T},
    x::AbstractVector{T},
    mu,
    kappa_sigma,
) where T
    map!(
        (z, x) -> max(min(z, (kappa_sigma*mu)/x), (mu/kappa_sigma)/x),
        z, z, x
    )
    return
end

function reset_bound_dual!(
    z::AbstractVector{T},
    x1::AbstractVector{T},
    x2::AbstractVector{T},
    mu,
    kappa_sigma,
) where T
    map!(
        (z,x1,x2) -> max(min(z, (kappa_sigma*mu)/(x1-x2)), (mu/kappa_sigma)/(x1-x2)),
        z,z,x1,x2
    )
    return
end


function dual_inf_perturbation!(px, ind_llb, ind_uub, mu, kappa_d)
    @views begin
        px[ind_llb] .-= mu*kappa_d
        px[ind_uub] .+= mu*kappa_d
    end
end

"""
    get_barrier_term(x, xb, mu)

The log-barrier term `-mu * log(x - xb)` of a variable `x` with lower bound `xb`, and `Inf`
when `x < xb`. For an upper bound `xu`, call `get_barrier_term(xu, x, mu)`.
"""
function get_barrier_term(x::T, xb::T, mu::T) where {T}
    d = x - xb
    if d < 0
        return T(Inf)
    else
        return -mu * log(d)
    end
end

function get_varphi(obj_val, x_lr, xl_r, xu_r, x_ur, mu)
    varphi = obj_val
    for ii in eachindex(x_lr)
        varphi += get_barrier_term(x_lr[ii], xl_r[ii], mu)
    end
    for ii in eachindex(xu_r)
        varphi += get_barrier_term(xu_r[ii], x_ur[ii], mu)
    end
    return varphi
end

function get_varphi_d(
        f::AbstractVector{T},
        x::AbstractVector{T},
        xl::AbstractVector{T},
        xu::AbstractVector{T},
        dx::AbstractVector{T},
        mu,
    ) where {T}
    varphi_d = zero(T)
    for ii in eachindex(f)
        varphi_d += (f[ii] - mu / (x[ii] - xl[ii]) + mu / (xu[ii] - x[ii])) * dx[ii]
    end
    return varphi_d
end

@inline get_theta(c) = norm(c, 1)

function get_rel_search_norm(x::AbstractVector{T}, dx::AbstractVector{T}) where {T}
    rel_search_norm = zero(T)
    for ii in eachindex(x)
        rel_search_norm = max(rel_search_norm, abs(dx[ii]) / (one(T) + abs(x[ii])))
    end
    return rel_search_norm
end


# The scalars one phase of the interior-point iteration reads together. These host methods
# compute each scalar on its own; a GPU backend computes all of them in one reduction, so the
# host waits for the device once per phase.

"""
    get_convergence_values(y, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max)

`(; sd, sc, inf_pr, inf_du, inf_compl)` of the convergence check: the scaling factors, and the
primal infeasibility, scaled dual infeasibility and scaled complementarity (with `mu = 0`).
"""
function get_convergence_values(y, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max)
    T = eltype(c)
    sd = get_sd(y, zl_r, zu_r, s_max)
    sc = get_sc(zl_r, zu_r, s_max)
    return (;
        sd, sc, inf_pr = get_inf_pr(c), inf_du = get_inf_du(f, zl, zu, jacl, sd),
        inf_compl = get_inf_compl(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, zero(T), sc),
    )
end

"""
    get_line_search_values(obj_val, c, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau)

`(; theta, varphi, varphi_d, alpha_max, alpha_z, rel_search_norm)` at the start of the filter line
search, for the step `(dx, dzl, dzu)`.
"""
function get_line_search_values(obj_val, c, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau)
    return (;
        theta = get_theta(c), varphi = get_varphi(obj_val, x_lr, xl_r, xu_r, x_ur, mu),
        varphi_d = get_varphi_d(f, x, xl, xu, dx, mu), alpha_max = get_alpha_max(x, xl, xu, dx, tau),
        alpha_z = get_alpha_z(zl_r, zu_r, dzl, dzu, tau), rel_search_norm = get_rel_search_norm(x, dx),
    )
end

"""
    get_trial_values(obj_val, c, x_lr, xl_r, xu_r, x_ur, mu)

`(; theta, varphi)` at a trial point of the line search.
"""
get_trial_values(obj_val, c, x_lr, xl_r, xu_r, x_ur, mu) = (; theta = get_theta(c), varphi = get_varphi(obj_val, x_lr, xl_r, xu_r, x_ur, mu))

"""
    get_unscaled_values(f, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar, keep = nothing)

`(; inf_du, constr_viol)` of the unscaled problem, for the termination test, before the division
of `inf_du` by the objective scaling. `inf_du` is the ∞-norm of `f - zl + zu + jacl` with the
entry of each slack (after the first `nvar`) multiplied by the scaling of its row. `constr_viol`
is the ∞-norm over the rows of `|c| / con_scale` on the equality rows `ind_eq` and, on the
inequality rows `ind_ineq`, of the violation of the slack bounds by `c + s` divided by
`con_scale`. `keep`, if given, is zero for each slack held by [`HoldEquality`](@ref), which has no
bounds but stays at the right-hand side of its row: its violation is `|c|`, as on the equality
rows. Both come from one reduction, on the device of `f` for a GPU array.
"""
function get_unscaled_values(f, zl, zu, jacl, c, x, xl, xu, ind_eq, ind_ineq, con_scale, nvar, keep = nothing)
    T = eltype(f)
    n, ne, ns = length(f), length(ind_eq), length(ind_ineq)
    o = zero(T)
    # one reduction over the entries of f, the equality rows and the slacks, laid end to end
    inf_du, constr_viol = _index_mapreduce(
        function (i)
            return @inbounds if i <= n
                d = abs(f[i] - zl[i] + zu[i] + jacl[i])
                (i <= nvar ? d : d * con_scale[ind_ineq[i - nvar]], o)
            elseif i <= n + ne
                r = ind_eq[i - n]
                (o, abs(c[r]) / con_scale[r])
            else
                k = i - n - ne
                r, j = ind_ineq[k], nvar + k
                g = c[r] + x[j]
                (o, (_is_slack_held(keep, k) ? abs(c[r]) : max(xl[j] - g, g - xu[j], o)) / con_scale[r])
            end
        end,
        (a, b) -> (max(a[1], b[1]), max(a[2], b[2])),
        1:(n + ne + ns), f;
        init = (o, o),
    )
    return (; inf_du, constr_viol)
end

_is_slack_held(::Nothing, k) = false
_is_slack_held(keep, k) = @inbounds iszero(keep[k])

# `mapreduce(f, op, itr; init)` over an index range `itr` whose mapped function reads arrays like
# `x`; MadCoreGPUExt runs it on the device of a GPU array `x`.
_index_mapreduce(f, op, itr, x; init) = mapreduce(f, op, itr; init)

"""
    get_quality_steps(x, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau)

`(; alpha_pr, alpha_du)`, the step lengths of the step `(dx, dzl, dzu)` in the quality function of
the adaptive barrier update.
"""
get_quality_steps(x, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau) = (; alpha_pr = get_alpha_max(x, xl, xu, dx, tau), alpha_du = get_alpha_z(zl_r, zu_r, dzl, dzu, tau))

"""
    get_quality_compl(x_lr, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du)

`(; inf_compl_lb, inf_compl_ub)`, the complementarity terms `‖(X + αp ΔX - Xl) (Zl + αd ΔZl)‖²` and
`‖(Xu - X - αp ΔX) (Zu + αd ΔZu)‖²` of the quality function of the adaptive barrier update.
"""
function get_quality_compl(x_lr, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du)
    T = eltype(x_lr)
    lb = zero(T)
    for i in eachindex(x_lr)
        lb += ((x_lr[i] + alpha_pr * dx_lr[i] - xl_r[i]) * (zl_r[i] + alpha_du * dzl[i]))^2
    end
    ub = zero(T)
    for i in eachindex(x_ur)
        ub += ((xu_r[i] - x_ur[i] - alpha_pr * dx_ur[i]) * (zu_r[i] + alpha_du * dzu[i]))^2
    end
    return (; inf_compl_lb = lb, inf_compl_ub = ub)
end
