# A chained problem with callbacks written as broadcasts over the model's array type, so
# the same model runs on the CPU and on any GPU array type (like an ExaModels model):
#   min Σ (xᵢ - 0.3)²  s.t.  xᵢ² + xᵢ₊₁² = 1 for odd i, ≤ 1 for even i,  -2 ≤ x ≤ 2,
# optionally with x₁ fixed at 0.5. The inequality rows exercise the condensed KKT path
# that only inequalities reach; the fixed variable, the fixed-variable handler.
struct PrecompileChainModel{T, VT, VI} <: NLPModels.AbstractNLPModel{T, VT}
    meta::NLPModels.NLPModelMeta{T, VT}
    counters::NLPModels.Counters
    jrows::VI
    jcols::VI
end

_device(like, v::Vector) = like isa Array ? v : copyto!(similar(like, eltype(v), length(v)), v)

function PrecompileChainModel(n::Int, like::AbstractVector{T}; fixed::Bool = false) where {T}
    jrows = vec(repeat((1:n-1)', 2))          # constraint i touches x[i] and x[i+1]
    jcols = vec(vcat((1:n-1)', (2:n)'))
    meta = NLPModels.NLPModelMeta(
        n;
        ncon = n - 1,
        nnzj = 2 * (n - 1),
        nnzh = n,
        x0 = fill!(similar(like, n), T(0.5)),
        lvar = _device(like, T[(fixed && i == 1) ? T(0.5) : T(-2) for i in 1:n]),
        uvar = _device(like, T[(fixed && i == 1) ? T(0.5) : T(2) for i in 1:n]),
        y0 = fill!(similar(like, n - 1), zero(T)),
        lcon = _device(like, T[isodd(i) ? zero(T) : T(-Inf) for i in 1:n-1]),
        ucon = fill!(similar(like, n - 1), zero(T)),
    )
    return PrecompileChainModel(meta, NLPModels.Counters(), _device(like, jrows), _device(like, jcols))
end

# Constants are converted to T, so Float32 models run no Float64 code (Metal has no Float64).
NLPModels.obj(m::PrecompileChainModel{T}, x::AbstractVector) where {T} = sum(abs2, x .- T(0.3))
NLPModels.grad!(m::PrecompileChainModel{T}, x::AbstractVector, g::AbstractVector) where {T} =
    (g .= 2 .* (x .- T(0.3)); g)
function NLPModels.cons!(m::PrecompileChainModel, x::AbstractVector, c::AbstractVector)
    n = length(x)
    c .= view(x, 1:n-1) .^ 2 .+ view(x, 2:n) .^ 2 .- 1
    return c
end
NLPModels.jac_structure!(m::PrecompileChainModel, I::AbstractVector, J::AbstractVector) =
    (copyto!(I, m.jrows); copyto!(J, m.jcols); (I, J))
function NLPModels.jac_coord!(m::PrecompileChainModel, x::AbstractVector, J::AbstractVector)
    n = length(x)
    view(J, 1:2:2n-2) .= 2 .* view(x, 1:n-1)
    view(J, 2:2:2n-2) .= 2 .* view(x, 2:n)
    return J
end
function NLPModels.jprod!(m::PrecompileChainModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector)
    n = length(x)
    Jv .= 2 .* view(x, 1:n-1) .* view(v, 1:n-1) .+ 2 .* view(x, 2:n) .* view(v, 2:n)
    return Jv
end
function NLPModels.jtprod!(m::PrecompileChainModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector)
    n = length(x)
    fill!(Jtv, zero(eltype(Jtv)))
    view(Jtv, 1:n-1) .+= 2 .* view(x, 1:n-1) .* v
    view(Jtv, 2:n) .+= 2 .* view(x, 2:n) .* v
    return Jtv
end
function NLPModels.hess_structure!(m::PrecompileChainModel, I::AbstractVector, J::AbstractVector)
    n = length(I)
    I .= 1:n; J .= 1:n
    return I, J
end
function NLPModels.hess_coord!(m::PrecompileChainModel{T}, x::AbstractVector, y::AbstractVector,
                               H::AbstractVector; obj_weight = one(T)) where {T}
    n = length(x)
    H .= 2 * T(obj_weight)
    view(H, 1:n-1) .+= 2 .* y
    view(H, 2:n) .+= 2 .* y
    return H
end

"""
    _precompile_solves(like; sizes = (100, 20000), presets = (ShiftedPreset, AugmentedPreset, CondensedPreset), options...)

Solve `PrecompileChainModel`s stored in arrays like `like` (a `Vector`, `CuVector`, ...)
with and without a fixed variable at each of `sizes`, since large problems use different
reduction and scan kernels on a GPU, and run the restoration phases on a solved
instance, which these problems never enter on their own. The first of `presets` (the
caller's default) runs at every size, the others, whose barrier rules and iterative
refinement differ, at the first size. `options` are passed to the solver (e.g.
`linear_solver`). Models are built here so that, when this runs inside
`@compile_workload`, the code compiled while building them is kept too.
"""
function _precompile_solves(
        like::AbstractVector; sizes = (100, 20000), presets = (ShiftedPreset, AugmentedPreset, CondensedPreset), options...,
    )
    runs = [(preset, n) for (k, preset) in enumerate(presets) for n in (k == 1 ? sizes : sizes[1:1])]
    for (preset, n) in runs, fixed in (false, true)
        madnlp(PrecompileChainModel(n, like; fixed); print_level = ERROR, preset, options...)
    end
    for (preset, n) in runs
        solver = MadNLPSolver(ModelBarrier(PrecompileChainModel(n, like));
                              print_level = ERROR, max_iter = 30, preset, options...)
        solve!(solver)
        # restoration stops at the iteration limit, which a slower barrier rule may have reached
        get_opt(solver).max_iter = get_cnt(solver).k + 30
        restore!(solver)
        robust!(solver)
    end
    return nothing
end

"""
    _precompile_linear_solver(like, linear_solver; fixed = (false, true))

Solve a small `PrecompileChainModel` stored in arrays like `like` with `linear_solver`,
with and without a fixed variable (as listed in `fixed`), since a fixed variable changes
the callback type the KKT system is built with.
The KKT system holds its linear solver in a [`LinearSolverBarrier`](@ref), so the
interior-point code compiled by [`_precompile_solves`](@ref) is shared by all linear
solvers; this compiles only what is specific to `linear_solver`.
"""
function _precompile_linear_solver(like::AbstractVector, linear_solver; fixed = (false, true))
    for f in fixed
        madnlp(PrecompileChainModel(100, like; fixed = f); print_level = ERROR, linear_solver)
    end
    return nothing
end

# The HS15 test problem, used by the workloads of MadNLP, cuMadNLP and rocMadNLP and by the
# tests. With `dense = true` the model declares a dense Jacobian and Hessian, so MadNLP
# selects a dense KKT system.
struct HS15Model{T} <: NLPModels.AbstractNLPModel{T,Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end

function HS15Model(; T = Float64, x0 = zeros(T, 2), y0 = zeros(T, 2), dense::Bool = false)
    return HS15Model(
        NLPModels.NLPModelMeta(
            2,     #nvar
            ncon = 2,
            nnzj = 4,
            nnzh = 3,
            x0 = x0,
            y0 = y0,
            lvar = T[-Inf, -Inf],
            uvar = T[0.5, Inf],
            lcon = T[1.0, 0.0],
            ucon = T[Inf, Inf],
            sparse_jacobian = !dense,
            sparse_hessian = !dense,
            minimize = true
        ),
        NLPModels.Counters()
    )
end

function NLPModels.obj(nlp::HS15Model{T}, x::AbstractVector) where T
    return T(100) * (x[2] - x[1]^2)^2 + (one(T) - x[1])^2
end

function NLPModels.grad!(nlp::HS15Model{T}, x::AbstractVector, g::AbstractVector) where T
    z = x[2] - x[1]^2
    g[1] = T(-400) * z * x[1] - T(2) * (one(T) - x[1])
    g[2] = T(200) * z
    return g
end

function NLPModels.cons!(nlp::HS15Model, x::AbstractVector, c::AbstractVector)
    c[1] = x[1] * x[2]
    c[2] = x[1] + x[2]^2
    return c
end

function NLPModels.jac_structure!(nlp::HS15Model, I::AbstractVector{T}, J::AbstractVector{T}) where T
    copyto!(I, [1, 1, 2, 2])
    copyto!(J, [1, 2, 1, 2])
    return I, J
end

function NLPModels.jac_coord!(nlp::HS15Model{T}, x::AbstractVector, J::AbstractVector) where T
    J[1] = x[2]       # (1, 1)
    J[2] = x[1]       # (1, 2)
    J[3] = one(T)     # (2, 1)
    J[4] = T(2)*x[2]  # (2, 2)
    return J
end

function NLPModels.jprod!(nlp::HS15Model{T}, x::AbstractVector, v::AbstractVector, jv::AbstractVector) where T
    jv[1] = x[2] * v[1] + x[1] * v[2]
    jv[2] = v[1] + T(2) * x[2] * v[2]
    return jv
end

function NLPModels.jtprod!(nlp::HS15Model{T}, x::AbstractVector, v::AbstractVector, jv::AbstractVector) where T
    jv[1] = x[2] * v[1] + v[2]
    jv[2] = x[1] * v[1] + T(2) * x[2] * v[2]
    return jv
end

function NLPModels.jac_dense!(nlp::HS15Model{T}, x::AbstractVector, J::AbstractMatrix) where T
    J[1, 1] = x[2]       # (1, 1)
    J[1, 2] = x[1]       # (1, 2)
    J[2, 1] = one(T)     # (2, 1)
    J[2, 2] = T(2)*x[2]  # (2, 2)
    return J
end

function NLPModels.hess_structure!(nlp::HS15Model, I::AbstractVector{T}, J::AbstractVector{T}) where T
    copyto!(I, [1, 2, 2])
    copyto!(J, [1, 1, 2])
    return I, J
end

function NLPModels.hess_coord!(nlp::HS15Model{T}, x, y, H::AbstractVector; obj_weight=one(T)) where T
    # Objective
    H[1] = obj_weight * (T(-400) * x[2] + T(1200) * x[1]^2 + T(2))
    H[2] = obj_weight * (T(-400) * x[1])
    H[3] = obj_weight * T(200)
    # First constraint
    H[2] += y[1]
    # Second constraint
    H[3] += y[2] * T(2)
    return H
end

function NLPModels.hess_dense!(nlp::HS15Model{T}, x, y, H::AbstractMatrix; obj_weight=one(T)) where T
    H[1, 1] = obj_weight * (T(-400) * x[2] + T(1200) * x[1]^2 + T(2))
    H[2, 1] = obj_weight * (T(-400) * x[1])
    H[2, 2] = obj_weight * T(200)
    # First constraint
    H[2, 1] += y[1]
    # Second constraint
    H[2, 2] += y[2] * T(2)
    H[1, 2] = H[2, 1]
    return H
end

"""
    _precompile_gpu(VT, T, pkg; sizes = (100, 20000), presets = (ShiftedPreset, AugmentedPreset, CondensedPreset), linear_solvers = ())

The precompile workload of a GPU bundle (`pkg`, a name for the warnings): solve HS15 and the
problems of [`_precompile_solves`](@ref) on arrays of type `VT{T}` (the first of `presets`
at every one of `sizes`, the others at the first), and run [`_precompile_linear_solver`](@ref)
for each of `linear_solvers`. A bundle calls this inside `@compile_workload` when its GPU
is usable, so the GPU code compiled here is cached in the bundle's package image. Each
step that fails (an unsupported routine, device busy, out of memory) is reported as a
warning and the remaining steps still run; GPU code of a failed step compiles on first use.
"""
function _precompile_gpu(
        ::Type{VT}, ::Type{T}, pkg::String; sizes = (100, 20000),
        presets = (ShiftedPreset, AugmentedPreset, CondensedPreset), linear_solvers = (),
    ) where {VT, T}
    like = VT{T}(undef, 0)
    _precompile_step(pkg, "HS15") do
        madnlp(MadCore.SparseWrapperModel(VT, HS15Model(; T)); print_level = ERROR)
    end
    # The entry point a script's `madnlp(model; print_level)` call compiles (`model` is
    # `@nospecialize`). A call from this function does not keep it in the package image.
    precompile(Core.kwcall, (@NamedTuple{print_level::MadCore.LogLevels}, typeof(madnlp), AbstractNLPModel))
    for (k, preset) in enumerate(presets)
        _precompile_step(pkg, string(preset)) do
            _precompile_solves(like; sizes = k == 1 ? sizes : sizes[1:1], presets = (preset,))
        end
    end
    for linear_solver in linear_solvers
        _precompile_step(() -> _precompile_linear_solver(like, linear_solver), pkg, string(linear_solver))
    end
    return nothing
end

function _precompile_step(f, pkg::String, step::String)
    try
        f()
    catch err
        Base.@warn "$pkg: the GPU precompile step $step failed; its GPU code compiles on first use" exception = (err, catch_backtrace())
    end
    return nothing
end
