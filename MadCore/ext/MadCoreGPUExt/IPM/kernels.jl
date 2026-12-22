# NOTE: All of these could probably be made more efficient via custom kernels or nonallocating mapreduce.
#       For now we just use the standard mapreduce functionality which may allocate.

function get_inf_du(f::VT, zl::VT, zu::VT, jacl::VT, sd) where {VT <: AbstractGPUVectorOrSubVector}
    return mapreduce((f, zl, zu, jacl) -> abs(f - zl + zu + jacl), max, f, zl, zu, jacl; init = zero(eltype(f))) / sd
end


# both bounds in one reduction over their indices laid end to end: one host synchronization
function get_inf_compl(x_lr::VT, xl_r::VT, zl_r::VT, xu_r::VT, x_ur::VT, zu_r::VT, mu, sc) where {VT <: AbstractGPUVectorOrSubVector}
    nlb, nub = length(x_lr), length(x_ur)
    return AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= nlb
                abs((x_lr[i] - xl_r[i]) * zl_r[i] - mu)
            else
                j = i - nlb
                abs((xu_r[j] - x_ur[j]) * zu_r[j] - mu)
            end
        end,
        max, 1:(nlb + nub); init = zero(eltype(x_lr)), backend = get_backend(x_lr),
    ) / sc
end

function get_min_complementarity(
        x_lr::AbstractGPUVectorOrSubVector{T},
        xl_r::AbstractGPUVectorOrSubVector{T},
        zl_r::AbstractGPUVectorOrSubVector{T},
        x_ur::AbstractGPUVectorOrSubVector{T},
        xu_r::AbstractGPUVectorOrSubVector{T},
        zu_r::AbstractGPUVectorOrSubVector{T}
    ) where {T}
    cc_lb = mapreduce((x_l, xl, zl) -> (x_l - xl) * zl, min, x_lr, xl_r, zl_r, init = T(Inf))
    cc_ub = mapreduce((x_u, xu, zu) -> (xu - x_u) * zu, min, x_ur, xu_r, zu_r, init = T(Inf))
    return min(cc_lb, cc_ub)
end

# The generic method takes `dot`s of these views, which scalar-index views through an index array
# on some GPU backends.
function get_average_complementarity(
        x_lr::AbstractGPUVectorOrSubVector{T},
        xl_r::AbstractGPUVectorOrSubVector{T},
        zl_r::AbstractGPUVectorOrSubVector{T},
        x_ur::AbstractGPUVectorOrSubVector{T},
        xu_r::AbstractGPUVectorOrSubVector{T},
        zu_r::AbstractGPUVectorOrSubVector{T}
    ) where {T}
    n_lb, n_ub = length(x_lr), length(x_ur)
    n_lb + n_ub == 0 && return zero(T)
    # both bounds in one reduction: one host synchronization
    cc = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= n_lb
                (x_lr[i] - xl_r[i]) * zl_r[i]
            else
                j = i - n_lb
                (xu_r[j] - x_ur[j]) * zu_r[j]
            end
        end,
        +, 1:(n_lb + n_ub); init = zero(T), backend = get_backend(x_lr),
    )
    return cc / (n_lb + n_ub)
end

function get_alpha_max(
        x::AbstractGPUVectorOrSubVector{T},
        xl::AbstractGPUVectorOrSubVector{T},
        xu::AbstractGPUVectorOrSubVector{T},
        dx::AbstractGPUVectorOrSubVector{T},
        tau,
    ) where {T}
    return min(
        mapreduce(
            (x, xl, dx) -> dx < 0 ? (-x + xl) * tau / dx : T(Inf),
            min,

            x, xl, dx,
            init = one(T)
        ),
        mapreduce(
            (x, xu, dx) -> dx > 0 ? (-x + xu) * tau / dx : T(Inf),
            min,
            x, xu, dx,
            init = one(T)
        )
    )
end

function get_alpha_z(
        zl_r::AbstractGPUVectorOrSubVector{T},
        zu_r::AbstractGPUVectorOrSubVector{T},
        dzl::AbstractGPUVectorOrSubVector{T},
        dzu::AbstractGPUVectorOrSubVector{T},
        tau,
    ) where {T}
    return min(
        mapreduce(
            (zl_r, dzl) -> dzl < 0 ? (-zl_r) * tau / dzl : T(Inf),
            min,
            zl_r, dzl,
            init = one(T)
        ),
        mapreduce(
            (zu_r, dzu) -> dzu < 0 ? (-zu_r) * tau / dzu : T(Inf),
            min,
            zu_r, dzu,
            init = one(T)
        )
    )
end

# The scalars of each phase of the interior-point iteration (see `MadCore.get_convergence_values`)
# on device arrays. Each phase computes all of them in one `mapreduce` over the indices of its
# vectors, laid end to end; an index contributes to the reductions over its own vector only, and
# the others get their initial values. AcceleratedKernels reduces the index range on the device,
# so the host waits for the device once per phase.

function MadCore.get_convergence_values(
        y::AbstractGPUVectorOrSubVector{T}, c, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, f, zl, zu, jacl, s_max;
        orig = nothing, xvar = nothing, mu = nothing
    ) where {T}
    m, nlb, nub, n = length(y), length(zl_r), length(zu_r), length(f)
    o = zero(T)
    # `orig` (length m) and `xvar` (at most n entries) ride along for ‖orig‖∞ and ‖xvar‖∞; empty when not given
    ob = orig === nothing ? similar(y, 0) : orig
    xv = xvar === nothing ? similar(y, 0) : xvar
    no, nx = length(ob), length(xv)
    # with `mu`: θ = ‖c‖₁, the barrier terms and the complementarity |(x - xl) zl - μ| of the progress test
    withmu = mu !== nothing
    μ = withmu ? T(mu) : o
    # (‖y‖₁, ‖zl‖₁, ‖zu‖₁, primal infeasibility, unscaled dual infeasibility, lower and upper complementarity,
    # ‖orig‖∞, ‖xvar‖∞)
    l1_y, l1_zl, l1_zu, inf_pr, du, compl_lb, compl_ub, inf_orig, norm_x, theta, bsum, compl_mu = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= m
                (abs(y[i]), o, o, abs(c[i]), o, o, o, i <= no ? abs(ob[i]) : o, o, withmu ? abs(c[i]) : o, o, o)
            elseif i <= m + nlb
                j = i - m
                (
                    o, abs(zl_r[j]), o, o, o, abs((x_lr[j] - xl_r[j]) * zl_r[j]), o, o, o, o,
                    withmu ? get_barrier_term(x_lr[j], xl_r[j], μ) : o, withmu ? abs((x_lr[j] - xl_r[j]) * zl_r[j] - μ) : o,
                )
            elseif i <= m + nlb + nub
                j = i - m - nlb
                (
                    o, o, abs(zu_r[j]), o, o, o, abs((xu_r[j] - x_ur[j]) * zu_r[j]), o, o, o,
                    withmu ? get_barrier_term(xu_r[j], x_ur[j], μ) : o, withmu ? abs((xu_r[j] - x_ur[j]) * zu_r[j] - μ) : o,
                )
            else
                j = i - m - nlb - nub
                (o, o, o, o, abs(f[j] - zl[j] + zu[j] + jacl[j]), o, o, o, j <= nx ? abs(xv[j]) : o, o, o, o)
            end
        end,
        (a, b) -> (
            a[1] + b[1], a[2] + b[2], a[3] + b[3], max(a[4], b[4]), max(a[5], b[5]), max(a[6], b[6]), max(a[7], b[7]),
            max(a[8], b[8]), max(a[9], b[9]), a[10] + b[10], a[11] + b[11], max(a[12], b[12]),
        ),
        1:(m + nlb + nub + n);
        init = (o, o, o, o, o, o, o, o, o, o, o, o), backend = get_backend(y),
    )
    sd = max(s_max, (l1_y + l1_zl + l1_zu) / max(1, m + nlb + nub)) / s_max
    sc = max(s_max, (l1_zl + l1_zu) / max(1, nlb + nub)) / s_max
    return (;
        sd, sc, inf_pr, inf_du = du / sd, inf_compl = max(compl_lb, compl_ub) / sc, inf_pr_orig = inf_orig, norm_x,
        theta, bsum, compl_mu,
    )
end

function MadCore.get_line_search_values(obj_val, c::AbstractGPUVectorOrSubVector{T}, x_lr, xl_r, zl_r, dzl, xu_r, x_ur, zu_r, dzu, f, x, xl, xu, dx, mu, tau) where {T}
    m, nlb, nub, n = length(c), length(zl_r), length(zu_r), length(x)
    o, l, inf = zero(T), one(T), T(Inf)
    # (θ, barrier terms of the lower and upper bounds, directional derivative of the barrier
    # function, step to the lower and upper bounds of x, of zl and of zu, relative step norm)
    theta, varphi_lb, varphi_ub, varphi_d, amax_lb, amax_ub, az_lb, az_ub, rel_search_norm = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= m
                (abs(c[i]), o, o, o, l, l, l, l, o)
            elseif i <= m + nlb
                j = i - m
                (o, get_barrier_term(x_lr[j], xl_r[j], mu), o, o, l, l, dzl[j] < 0 ? -zl_r[j] * tau / dzl[j] : inf, l, o)
            elseif i <= m + nlb + nub
                j = i - m - nlb
                (o, o, get_barrier_term(xu_r[j], x_ur[j], mu), o, l, l, l, dzu[j] < 0 ? -zu_r[j] * tau / dzu[j] : inf, o)
            else
                j = i - m - nlb - nub
                (
                    o, o, o, (f[j] - mu / (x[j] - xl[j]) + mu / (xu[j] - x[j])) * dx[j],
                    dx[j] < 0 ? (xl[j] - x[j]) * tau / dx[j] : inf,
                    dx[j] > 0 ? (xu[j] - x[j]) * tau / dx[j] : inf,
                    l, l, abs(dx[j]) / (l + abs(x[j])),
                )
            end
        end,
        (a, b) -> (
            a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4],
            min(a[5], b[5]), min(a[6], b[6]), min(a[7], b[7]), min(a[8], b[8]), max(a[9], b[9]),
        ),
        1:(m + nlb + nub + n);
        init = (o, o, o, o, l, l, l, l, o), backend = get_backend(c),
    )
    return (;
        theta, varphi = obj_val + varphi_lb + varphi_ub, varphi_d,
        alpha_max = min(amax_lb, amax_ub), alpha_z = min(az_lb, az_ub), rel_search_norm,
    )
end

function MadCore.get_trial_values(
        obj_val, c::AbstractGPUVectorOrSubVector{T}, x_lr, xl_r, xu_r, x_ur, mu;
        zl_r = nothing, zu_r = nothing, sc = one(T), obj_dev = nothing
    ) where {T}
    m, nlb, nub = length(c), length(x_lr), length(x_ur)
    o = zero(T)
    # the multipliers, when given, add the complementarity of `get_inf_compl` with this mu
    zl = zl_r === nothing ? similar(c, 0) : zl_r
    zu = zu_r === nothing ? similar(c, 0) : zu_r
    withz = zl_r !== nothing
    # the objective, from the device array `obj_dev` when given: every index carries it, and the
    # reduction keeps it (min of equal values), so it comes back in the same transfer
    od = obj_dev === nothing ? fill!(similar(c, 1), T(obj_val)) : obj_dev
    inf = T(Inf)
    # (θ, barrier terms of the lower and upper bounds, complementarity, objective)
    theta, varphi_lb, varphi_ub, compl, obj = AcceleratedKernels.mapreduce(
        function (i)
            ov = @inbounds od[1]
            return @inbounds if i <= m
                (abs(c[i]), o, o, o, ov)
            elseif i <= m + nlb
                j = i - m
                (o, get_barrier_term(x_lr[j], xl_r[j], mu), o, withz ? abs((x_lr[j] - xl_r[j]) * zl[j] - mu) : o, ov)
            else
                j = i - m - nlb
                (o, o, get_barrier_term(xu_r[j], x_ur[j], mu), withz ? abs((xu_r[j] - x_ur[j]) * zu[j] - mu) : o, ov)
            end
        end,
        (a, b) -> (a[1] + b[1], a[2] + b[2], a[3] + b[3], max(a[4], b[4]), min(a[5], b[5])),
        1:(m + nlb + nub);
        init = (o, o, o, o, inf), backend = get_backend(c),
    )
    m + nlb + nub == 0 && (obj = obj_dev === nothing ? T(obj_val) : T(Array(obj_dev)[1]))
    return (; theta, varphi = obj + varphi_lb + varphi_ub, inf_compl = compl / sc, obj)
end

function MadCore.get_quality_steps(x::AbstractGPUVectorOrSubVector{T}, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau) where {T}
    n, nlb, nub = length(x), length(zl_r), length(zu_r)
    l, inf = one(T), T(Inf)
    # (αp, αd) as in `get_alpha_max` and `get_alpha_z`
    alpha_pr, alpha_du = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= n
                (min(dx[i] < 0 ? (xl[i] - x[i]) * tau / dx[i] : inf, dx[i] > 0 ? (xu[i] - x[i]) * tau / dx[i] : inf), l)
            elseif i <= n + nlb
                j = i - n
                (l, dzl[j] < 0 ? -zl_r[j] * tau / dzl[j] : inf)
            else
                j = i - n - nlb
                (l, dzu[j] < 0 ? -zu_r[j] * tau / dzu[j] : inf)
            end
        end,
        (a, b) -> (min(a[1], b[1]), min(a[2], b[2])),
        1:(n + nlb + nub);
        init = (l, l), backend = get_backend(x),
    )
    return (; alpha_pr, alpha_du)
end

function MadCore.get_quality_compl(x_lr::AbstractGPUVectorOrSubVector{T}, xl_r, dx_lr, zl_r, dzl, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) where {T}
    nlb, nub = length(x_lr), length(x_ur)
    o = zero(T)
    inf_compl_lb, inf_compl_ub = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= nlb
                (((x_lr[i] + alpha_pr * dx_lr[i] - xl_r[i]) * (zl_r[i] + alpha_du * dzl[i]))^2, o)
            else
                j = i - nlb
                (o, ((xu_r[j] - x_ur[j] - alpha_pr * dx_ur[j]) * (zu_r[j] + alpha_du * dzu[j]))^2)
            end
        end,
        (a, b) -> (a[1] + b[1], a[2] + b[2]),
        1:(nlb + nub);
        init = (o, o), backend = get_backend(x_lr),
    )
    return (; inf_compl_lb, inf_compl_ub)
end

# the barrier terms of both bounds in one reduction (`get_varphi`): one host synchronization
function MadCore.barrier_sum(x_lr::AbstractGPUVectorOrSubVector{T}, xl_r, xu_r, x_ur, mu) where {T}
    nlb, nub = length(x_lr), length(x_ur)
    nlb + nub == 0 && return zero(T)
    return AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds if i <= nlb
                MadCore.get_barrier_term(x_lr[i], xl_r[i], mu)
            else
                j = i - nlb
                MadCore.get_barrier_term(xu_r[j], x_ur[j], mu)
            end
        end,
        +, 1:(nlb + nub); init = zero(T), backend = get_backend(x_lr),
    )
end

# (‖a‖_pa, ‖b‖_pb) in one reduction over the indices of a and b laid end to end
@inline _pacc(x, p) = p == 1 ? abs(x) : p == 2 ? abs2(x) : abs(x)
@inline _pcomb(u, v, p) = p == Inf ? max(u, v) : u + v
function MadCore.norm_pair(a::AbstractGPUVectorOrSubVector{T}, pa::Real, b::AbstractGPUVectorOrSubVector{T}, pb::Real) where {T}
    (pa in (1, 2, Inf) && pb in (1, 2, Inf)) || return (norm(a, pa), norm(b, pb))
    na, nb = length(a), length(b)
    o = zero(real(T))
    ra, rb = AcceleratedKernels.mapreduce(
        function (i)
            return @inbounds i <= na ? (_pacc(a[i], pa), o) : (o, _pacc(b[i - na], pb))
        end,
        (u, v) -> (_pcomb(u[1], v[1], pa), _pcomb(u[2], v[2], pb)),
        1:(na + nb); init = (o, o), backend = get_backend(a),
    )
    return (pa == 2 ? sqrt(ra) : ra, pb == 2 ? sqrt(rb) : rb)
end


# the quality function's step lengths and complementarity terms with one host synchronization: the
# step lengths are reduced into a device buffer that the complementarity reduction reads, and carries
# through its result
function MadCore.get_quality_values(steps::Tuple{AbstractGPUVectorOrSubVector{T}, Vararg}, compl::Tuple) where {T}
    x, xl, xu, dx, zl_r, zu_r, dzl, dzu, tau = steps
    x_lr, xl_r, dx_lr, zl_rc, dzlc, x_ur, xu_r, dx_ur, zu_rc, dzuc = compl
    n, nlb, nub = length(x), length(zl_r), length(zu_r)
    mlb, mub = length(x_lr), length(x_ur)
    mlb + mub == 0 && return invoke(MadCore.get_quality_values, Tuple{Tuple, Tuple}, steps, compl)
    backend = get_backend(x)
    l, inf, o = one(T), T(Inf), zero(T)
    alpha = KernelAbstractions.allocate(backend, Tuple{T, T}, 1)
    AcceleratedKernels.mapreducedim!(
        function (i)
            return @inbounds if i <= n
                (min(dx[i] < 0 ? (xl[i] - x[i]) * tau / dx[i] : inf, dx[i] > 0 ? (xu[i] - x[i]) * tau / dx[i] : inf), l)
            elseif i <= n + nlb
                j = i - n
                (l, dzl[j] < 0 ? -zl_r[j] * tau / dzl[j] : inf)
            else
                j = i - n - nlb
                (l, dzu[j] < 0 ? -zu_r[j] * tau / dzu[j] : inf)
            end
        end,
        (a, b) -> (min(a[1], b[1]), min(a[2], b[2])),
        alpha, 1:(n + nlb + nub); init = (l, l), backend,
    )
    inf_compl_lb, inf_compl_ub, alpha_pr, alpha_du = AcceleratedKernels.mapreduce(
        function (i)
            apr, adu = @inbounds alpha[1]
            return @inbounds if i <= mlb
                (((x_lr[i] + apr * dx_lr[i] - xl_r[i]) * (zl_rc[i] + adu * dzlc[i]))^2, o, apr, adu)
            else
                j = i - mlb
                (o, ((xu_r[j] - x_ur[j] - apr * dx_ur[j]) * (zu_rc[j] + adu * dzuc[j]))^2, apr, adu)
            end
        end,
        (a, b) -> (a[1] + b[1], a[2] + b[2], min(a[3], b[3]), min(a[4], b[4])),
        1:(mlb + mub); init = (o, o, inf, inf), backend,
    )
    return (; alpha_pr, alpha_du, inf_compl_lb, inf_compl_ub)
end
