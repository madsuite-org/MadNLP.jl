#=
    LinearSolver's interface
=#
"""
    AbstractLinearSolver

Abstract type for linear solver targeting
the resolution of the linear system ``Ax=b``.
"""
abstract type AbstractLinearSolver{T} end
abstract type AbstractLapackSolver{T, Alg} <: AbstractLinearSolver{T} end

"""
    introduce(::AbstractLinearSolver)

Print the name of the linear solver.
"""
function introduce end

"""
    factorize!(::AbstractLinearSolver)

Factorize the matrix ``A`` and updates the factors
inside the `AbstractLinearSolver` instance.
"""
function factorize! end

"""
    solve_linear_system!(::AbstractLinearSolver, x::AbstractVector)

Solve the linear system ``Ax = b``.

This function assumes the linear system has been
factorized previously with [`factorize!`](@ref).
"""
function solve_linear_system! end

"""
    is_supported(solver,T)

Return `true` if `solver` supports the floating point
number type `T`.

# Examples
```julia-repl
julia> is_supported(UmfpackSolver,Float64)
true

julia> is_supported(LDLSolver,Float32)
true
```
"""
function is_supported(::Type{LS},::Type{T}) where {LS <: AbstractLinearSolver, T <: AbstractFloat}
    return false
end

"""
    is_async(::AbstractLinearSolver)

Return `true` if the linear solver runs asynchronously
i.e., the `factorize!` and `solve_linear_system!` functions return before
the factorization and solve operations are completed.
"""
function is_async(::AbstractLinearSolver)
    return false
end

"""
    is_factorized(::AbstractLinearSolver)

Return `true` if the last call to [`factorize!`](@ref) succeeded. The default
returns `true`; solvers that can detect a failed factorization overload it.
MadNLPCore does not call it; MadIPM uses it to detect a failed factorization.
"""
is_factorized(::AbstractLinearSolver) = true

"""
    is_inertia(::AbstractLinearSolver)

Return `true` if the linear solver supports the
computation of the inertia of the linear system.
"""
function is_inertia end

"""
    inertia(::AbstractLinearSolver)

Return the inertia `(num_pos, num_zero, num_neg)` of the linear system
as a tuple.

### Note
The inertia is defined as a tuple ``(num_pos, num_zero, num_neg)``,
with
- ``num_pos``: number of positive eigenvalues
- ``num_zero``: number of zero eigenvalues
- ``num_neg``: number of negative eigenvalues
"""
function inertia end


function improve! end

"""
    analyze!(::AbstractLinearSolver)::Bool

Run the reordering and symbolic factorization now, if the solver would otherwise run them at
its next [`factorize!`](@ref), so that they are timed apart from the numeric factorization.
Return whether it ran them. The default runs nothing, and a solver's own symbolic phase then
counts in its factorization or its construction.
"""
analyze!(::AbstractLinearSolver) = false

"""
    set_block_structure!(opt, n_primal::Integer, n_dual::Integer) -> opt

Declare to a linear solver's option object the saddle-point partition
`(n_primal, n_dual)` of the matrix it is about to factorize (see
[`block_structure`](@ref)). The KKT system calls this *before* constructing the
solver, so the partition is available to the symbolic analysis and not only to
the numeric phase.

A solver that can exploit the partition declares mutable `n_primal` and/or
`n_dual` option fields, which are filled in here; for every other solver this is
a no-op, so no existing option type has to change.
"""
function set_block_structure!(opt, n_primal::Integer, n_dual::Integer)
    ismutable(opt) || return opt
    hasproperty(opt, :n_primal) && setproperty!(opt, :n_primal, Int(n_primal))
    hasproperty(opt, :n_dual)   && setproperty!(opt, :n_dual,   Int(n_dual))
    return opt
end

# Default function for AbstractKKTVector
function solve_linear_system!(s::AbstractLinearSolver, x::AbstractKKTVector)
    solve_linear_system!(s, full(x))
end

function solve_linear_system!(s::AbstractLinearSolver{T}, X::AbstractMatrix) where T
    n, nrhs = size(X)
    x = zeros(T, n)
    for i in 1:nrhs
        copyto!(x, 1, X, (i-1)*n + 1, n)
        solve_linear_system!(s, x)
        copyto!(X, (i-1)*n + 1, x, 1, n)
    end
end

"""
    LinearSolverBarrier{T} <: AbstractLinearSolver{T}

Wraps a linear solver behind an abstractly typed field, so a KKT system that stores it
has the same type for every linear solver. The interior-point code, which is specialized
on the KKT system type, is then compiled once and shared by all linear solvers; only the
calls forwarded below dispatch dynamically, a few times per iteration. They forward
through `Base.invokelatest`, so linear solver methods added by packages loaded later do
not invalidate the compiled interior-point code. Fields of the
wrapped solver are reachable as fields of the barrier; the solver itself is `wrapped`.

Once [`attach_counters!`](@ref) has given the barrier a `MadNLPCounters`, every
`solve_linear_system!` through it is counted in `triangular_solve_cnt` and timed in
`triangular_solve_time`.
"""
struct LinearSolverBarrier{T} <: AbstractLinearSolver{T}
    wrapped::AbstractLinearSolver{T}
    counters::Base.RefValue{Union{Nothing, MadNLPCounters}}
end
LinearSolverBarrier(s::AbstractLinearSolver{T}) where {T} =
    LinearSolverBarrier{T}(s, Ref{Union{Nothing, MadNLPCounters}}(nothing))
LinearSolverBarrier(s::LinearSolverBarrier) = s

Base.getproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped ? getfield(s, :wrapped) : getproperty(getfield(s, :wrapped), name)
Base.hasproperty(s::LinearSolverBarrier, name::Symbol) =
    name === :wrapped || hasproperty(getfield(s, :wrapped), name)

"""
    attach_counters!(linear_solver, cnt::MadNLPCounters)

Count and time the triangular solves of `linear_solver` in `cnt`. Only a
[`LinearSolverBarrier`](@ref) records them; for other solvers this does nothing.
"""
attach_counters!(s::LinearSolverBarrier, cnt::MadNLPCounters) = (getfield(s, :counters)[] = cnt; nothing)
attach_counters!(s, cnt) = nothing

function _timed_triangular_solve!(s::LinearSolverBarrier, x, f = solve_linear_system!)
    cnt = getfield(s, :counters)[]
    cnt === nothing && return Base.invokelatest(f, s.wrapped, x)
    cnt.triangular_solve_cnt += 1
    return @timed_region cnt :triangular_solve_time Base.invokelatest(f, s.wrapped, x)
end

introduce(s::LinearSolverBarrier) = Base.invokelatest(introduce, s.wrapped)
factorize!(s::LinearSolverBarrier) = (Base.invokelatest(factorize!, s.wrapped); s)
solve_linear_system!(s::LinearSolverBarrier, x::AbstractVector) = _timed_triangular_solve!(s, x)
solve_linear_system!(s::LinearSolverBarrier, x::AbstractKKTVector) = _timed_triangular_solve!(s, x)
solve_linear_system!(s::LinearSolverBarrier, X::AbstractMatrix) = _timed_triangular_solve!(s, X)
is_factorized(s::LinearSolverBarrier) = Base.invokelatest(is_factorized, s.wrapped)::Bool
is_inertia(s::LinearSolverBarrier) = Base.invokelatest(is_inertia, s.wrapped)::Bool
inertia(s::LinearSolverBarrier) = Base.invokelatest(inertia, s.wrapped)
improve!(s::LinearSolverBarrier) = Base.invokelatest(improve!, s.wrapped)::Bool
solve_abs_linear_system!(s::LinearSolverBarrier, x::AbstractVector) =
    _timed_triangular_solve!(s, x, solve_abs_linear_system!)
solve_half_abs_linear_system!(s::LinearSolverBarrier, x::AbstractVector, forward::Bool) =
    _timed_triangular_solve!(s, x, (ls, y) -> solve_half_abs_linear_system!(ls, y, forward))
solve_half_lower!(s::LinearSolverBarrier, x::AbstractVector, forward::Bool) =
    _timed_triangular_solve!(s, x, (ls, y) -> solve_half_lower!(ls, y, forward))
apply_half_abs_diag!(s::LinearSolverBarrier, x::AbstractVector, skip) = Base.invokelatest(apply_half_abs_diag!, s.wrapped, x, skip)
abs_pivot_info(s::LinearSolverBarrier) = Base.invokelatest(abs_pivot_info, s.wrapped)
set_abs_floor!(s::LinearSolverBarrier, v) = Base.invokelatest(set_abs_floor!, s.wrapped, v)
analyze!(s::LinearSolverBarrier) = Base.invokelatest(analyze!, s.wrapped)::Bool
is_async(s::LinearSolverBarrier) = Base.invokelatest(is_async, s.wrapped)::Bool

"""
    solve_abs_linear_system!(linear_solver, x::AbstractVector)

Overwrite `x` with `(L|D|Lᵀ)⁻¹ x`, where `LDLᵀ` is the factorization held by `linear_solver`
and `|D|` takes the absolute value of each pivot. `L|D|Lᵀ` is symmetric positive definite even
when the factorized matrix is indefinite, which makes it a preconditioner for MINRES-type
methods ([`MinaresIterator`](@ref)). Implemented by the solvers that expose their factors.
"""
function solve_abs_linear_system!(linear_solver::AbstractLinearSolver, x::AbstractVector)
    error("solve_abs_linear_system! is not implemented for $(typeof(linear_solver))")
end

"""
    set_abs_floor!(linear_solver, v)

Set the absolute floor on the pivot magnitudes used by [`solve_abs_linear_system!`](@ref) and
return the previous floor (`nothing` when the solver has no such floor).
"""
set_abs_floor!(linear_solver::AbstractLinearSolver, v) = nothing

"""
    solve_half_abs_linear_system!(linear_solver, x::AbstractVector, forward::Bool)

The split solves of `M = L̂ L̂ᵀ = L|D|Lᵀ` (see [`solve_abs_linear_system!`](@ref)): with `forward`,
`x ← L̂⁻¹ x`; otherwise `x ← L̂⁻ᵀ x`. The vector between the two is in the linear solver's own
(pivot) order. `L̂⁻¹ K L̂⁻ᵀ` is the symmetrically preconditioned matrix, formed without the
`M⁻¹` inner products of centered preconditioning.
"""
function solve_half_abs_linear_system!(linear_solver::AbstractLinearSolver, x::AbstractVector, forward::Bool)
    error("solve_half_abs_linear_system! is not implemented for $(typeof(linear_solver))")
end

"""
    solve_half_lower!(linear_solver, x, forward::Bool)
    apply_half_abs_diag!(linear_solver, x, skip)
    abs_pivot_info(linear_solver)

The two parts of [`solve_half_abs_linear_system!`](@ref), `L̂⁻¹ = |B̃|^{-1/2} · (G L⁻¹ P W)`, kept
apart so that a caller can merge pivots of its own (the bound slacks of the unreduced system)
with pivots of the factorization: `solve_half_lower!` applies the unit lower part (forward) or its
transpose; `apply_half_abs_diag!` applies `|B̃|^{-1/2}` except on the pivots marked in `skip`;
`abs_pivot_info` gives the pivot of each row (`iperm`), the signed pivots `d`, the blocks `pair`,
and the row scaling `w` (`W`, ones without scaling).
"""
function solve_half_lower! end
function apply_half_abs_diag! end
function abs_pivot_info end

#=
    Iterator's interface
=#
abstract type AbstractIterator{T} end

"""
    solve_refine!(x::VT, ::AbstractIterator, b::VT, w::VT) where {VT <: AbstractKKTVector}

Solve the linear system ``Ax = b`` using iterative
refinement. The object `AbstractIterator` stores an instance
of a [`AbstractLinearSolver`](@ref) for the backsolve
operations.

### Notes
This function assumes the matrix stored in the linear solver
has been factorized previously.

"""
function solve_refine! end

# LinearSolverExceptions
struct SymbolicException <: Exception end
struct FactorizationException <: Exception end
struct SolveException <: Exception end
struct InertiaException <: Exception end
LinearSolverException=Union{SymbolicException,FactorizationException,SolveException,InertiaException}

@enum(
    LinearFactorization::Int,
    BUNCHKAUFMAN = 1,
    LU = 2,
    QR = 3,
    CHOLESKY = 4,
    LDL = 5,
    EVD = 6,
)

# iterative solvers
include("backsolve.jl")

#=
    DEFAULT SOLVERS
=#

# dense solvers
include("lapack_common.jl")
include("lapack.jl")

# sparse solvers, implemented in package extensions
include("markers.jl")
include("scaling.jl")
include("ordering.jl")
