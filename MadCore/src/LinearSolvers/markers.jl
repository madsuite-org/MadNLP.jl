# `linear_solver` is intentionally left broad: any type is accepted, not only subtypes
# of `AbstractLinearSolver`. A package that keeps
# MadCore as a weak dependency cannot subtype them in its main module, so it exports a
# plain type and implements these methods in its extension, without `setglobal!`.
"""
    create_linear_solver(linear_solver::Type, A; opt = default_options(linear_solver), logger = MadNLPLogger())

Build the linear solver selected by `linear_solver` for the matrix `A`, a sparse or
dense matrix as given by `input_type`. Every linear solver implements it,
together with `default_options`, `input_type` and `is_supported`, which are called
with the type. A package that keeps MadCore as a weak dependency can export a plain
`struct FooSolver end` and define these methods in its extension.

A marker such as [`MumpsSolver`](@ref) is an empty subtype of [`AbstractSolverMarker`](@ref)
whose package extension names the solver implementing it with [`solver_type`](@ref);
until the extension is loaded, the `MethodError` names the package to load.
"""
function create_linear_solver end

"""
    AbstractSolverMarker

Supertype of the markers of the linear solvers implemented in package extensions. A
marker `M` forwards `create_linear_solver`, `default_options`, `input_type` and
`is_supported` to the solver `solver_type(M)`.
"""
abstract type AbstractSolverMarker end

"""
    solver_type(marker::Type{<:AbstractSolverMarker})

Return the linear solver type implementing `marker`. Defined by the extension that
implements it, e.g. `MadCore.solver_type(::Type{MadCore.MumpsSolver}) = MumpsState`.
"""
function solver_type end

create_linear_solver(::Type{M}, A; kwargs...) where {M <: AbstractSolverMarker} = solver_type(M)(A; kwargs...)
default_options(::Type{M}) where {M <: AbstractSolverMarker} = default_options(solver_type(M))
input_type(::Type{M}) where {M <: AbstractSolverMarker} = input_type(solver_type(M))
is_supported(::Type{M}, ::Type{T}) where {M <: AbstractSolverMarker, T <: AbstractFloat} = is_supported(solver_type(M), T)

"""
    backend_package(marker::Type)

Return the name of the package that loads the extension implementing `marker`.
"""
function backend_package end

# A marker or an ordering whose extension is not loaded has no methods; this hint names the
# package to load in the resulting `MethodError`.
_extension_marker(f, M::Type) = f in (create_linear_solver, default_options, input_type, is_supported, solver_type) ? M : nothing
_extension_marker(f, o::AbstractOrdering) = f === ordering_permutation ? typeof(o) : nothing
_extension_marker(f, x) = nothing
function _missing_extension_hint(io, exc, argtypes, kwargs)
    isempty(exc.args) && return
    M = _extension_marker(exc.f, exc.args[1])
    (M !== nothing && hasmethod(backend_package, Tuple{Type{M}})) || return
    print(io, "\n$(nameof(M)) is implemented in a package extension that is not loaded. ")
    print(io, "Load $(backend_package(M)) to use $(nameof(M)).")
end

"""
    MumpsSolver

Select the sparse symmetric indefinite solver MUMPS. Implemented in the extension
loaded by `MUMPS_seq_jll` and `OpenBLAS32_jll`.
"""
struct MumpsSolver <: AbstractSolverMarker end
backend_package(::Type{MumpsSolver}) = "MUMPS_seq_jll and OpenBLAS32_jll"

"""
    LDLSolver

Select the sparse LDLᵀ factorization of LDLFactorizations.jl. Implemented in the
extension loaded by `LDLFactorizations`.
"""
struct LDLSolver <: AbstractSolverMarker end
backend_package(::Type{LDLSolver}) = "LDLFactorizations"

"""
    UmfpackSolver

Select the sparse LU factorization of UMFPACK. Implemented in the extension loaded
by `SuiteSparse`.
"""
struct UmfpackSolver <: AbstractSolverMarker end
backend_package(::Type{UmfpackSolver}) = "SuiteSparse"

"""
    CHOLMODSolver

Select the sparse Cholesky or LDLᵀ factorization of CHOLMOD. Implemented in the
extension loaded by `SuiteSparse`.
"""
struct CHOLMODSolver <: AbstractSolverMarker end
backend_package(::Type{CHOLMODSolver}) = "SuiteSparse"

"""
    AccelerateSolver

Select the sparse LDLᵀ factorization of Apple Accelerate (threshold partial pivoting by
default), which reports the inertia on macOS 13 and later. Implemented in the extension
loaded by `AppleAccelerate`, on macOS only.
"""
struct AccelerateSolver <: AbstractSolverMarker end
backend_package(::Type{AccelerateSolver}) = "AppleAccelerate"

"""
    DummySolver

Default sparse linear solver of MadCore and MadNLPCore, which ship without one.
Options and solver setup accept it, but building it throws an error asking for the
option `linear_solver`. MadNLP replaces it with [`MumpsSolver`](@ref).
"""
struct DummySolver{T} <: AbstractLinearSolver{T} end

@kwdef mutable struct DummySolverOptions <: AbstractOptions end

function DummySolver(args...; kwargs...)
    error(
        "No sparse linear solver is selected. Pass the option `linear_solver` " *
        "(for example `linear_solver = LDLSolver` with LDLFactorizations loaded), " *
        "or load MadNLP, which uses MUMPS by default.",
    )
end
default_options(::Type{DummySolver}) = DummySolverOptions()
input_type(::Type{DummySolver}) = :csc
is_supported(::Type{DummySolver}, ::Type{T}) where {T <: AbstractFloat} = true
create_linear_solver(::Type{DummySolver}, A; kwargs...) = DummySolver(A; kwargs...)

"""
    KrylovIterator

Select GMRES iterative refinement of the KKT system, preconditioned by the
factorized KKT system, with the option `iterator = KrylovIterator`. The extension
loaded by `Krylov` makes `KrylovIterator(kkt; opt, cnt, logger)` build the iterator
and defines its `default_options`.
"""
struct KrylovIterator end
backend_package(::Type{KrylovIterator}) = "Krylov"

"""
    MinaresIterator

Select MinAres iterative refinement of the augmented KKT system with the option `iterator =
MinaresIterator`. MinAres runs on the reduced (augmented) system, which is symmetric, and is
preconditioned by `L|D|Lᵀ`, the symmetric positive definite matrix built from the `LDLᵀ`
factors of the factorized system (see [`solve_abs_linear_system!`](@ref)); the bound
multipliers are recovered from its solution. The extension loaded by `Krylov` makes
`MinaresIterator(kkt; opt, cnt, logger)` build the iterator and defines its `default_options`.
"""
struct MinaresIterator end
backend_package(::Type{MinaresIterator}) = "Krylov"

"""
    SymMinaresIterator

Select MinAres iterative refinement of the unreduced KKT system, made symmetric by scaling the
bound-multiplier columns by `Z^1/2` and their rows by `-/+Z^-1/2`, with the option `iterator =
SymMinaresIterator`. The preconditioner is `L̂ diag(L|D|Lᵀ, S) L̂ᵀ`, symmetric positive definite,
where `LDLᵀ` factorizes the augmented system, `S` holds the bound slacks and `L̂` eliminates the
bound columns. Bounds with zero multipliers are solved directly and left out of the system.
"""
struct SymMinaresIterator end
backend_package(::Type{SymMinaresIterator}) = "Krylov"

"""
    MinresIterator / SymMinresIterator

As [`MinaresIterator`](@ref) and [`SymMinaresIterator`](@ref), with MINRES in place of MinAres.
"""
struct MinresIterator end
struct SymMinresIterator end
backend_package(::Type{MinresIterator}) = "Krylov"
backend_package(::Type{SymMinresIterator}) = "Krylov"

"""
    SplitMinresIterator / SplitMinaresIterator

As [`MinresIterator`](@ref) and [`MinaresIterator`](@ref), with the preconditioner split: plain
MINRES or MinAres on `L̂⁻¹ K L̂⁻ᵀ`, where `L|D|Lᵀ = L̂ L̂ᵀ`, through
[`solve_half_abs_linear_system!`](@ref), so that no `M⁻¹` inner product is formed. Each solve stops
on the true residual of `K`.
"""
struct SplitMinresIterator end
struct SplitMinaresIterator end
backend_package(::Type{SplitMinresIterator}) = "Krylov"
backend_package(::Type{SplitMinaresIterator}) = "Krylov"

"""
    SplitMinaresAResidualIterator

[`SplitMinaresIterator`](@ref) stopped on MinAres's own quantity, the A-residual: each MinAres
solve and the refinement's accept test use `‖K r‖∞ / (‖K‖∞ (‖x‖∞ + ‖b‖∞))`, with `K` the
augmented matrix and `r` the augmented residual, in place of the residual `‖r‖∞ / (‖x‖∞ + ‖b‖∞)`.
"""
struct SplitMinaresAResidualIterator end

"""
    LsqrIterator / LsmrIterator

LSQR or LSMR refinement of the augmented system on `K N`, `N = (LDLᵀ)⁻¹` the signed factorization
(the preconditioner of [`KrylovIterator`](@ref)), with `(K N)ᵀ = N K`: short recurrences that
minimize `‖r‖₂` (LSQR) or `‖(K N)ᵀ r‖₂` (LSMR), the residual being that of `K`.
"""
struct LsqrIterator end
struct LsmrIterator end
backend_package(::Type{LsqrIterator}) = "Krylov"
backend_package(::Type{LsmrIterator}) = "Krylov"

"""
    CglsIterator

CG on `N K K N z = N K b`, `x = N z` (CGLS on `K N`, mathematically the same iterates as
[`LsqrIterator`](@ref)), stopped when the true residual `‖b - K x‖₂ ≤ tol ‖b‖₂`.
"""
struct CglsIterator end

"""
    SymSplitMinresIterator / SymSplitMinaresIterator / SymSplitMinaresAResidualIterator /
    SymLsqrIterator / SymLsmrIterator / SymCglsIterator

The split MINRES/MinAres (also stopped on the A-residual) and the LSQR/LSMR/CGLS refinements on
the unreduced KKT system made symmetric (`K̃ = R K C`, as [`SymMinaresIterator`](@ref)) instead
of the augmented system: the split solves extend `L|D|Lᵀ` by the bound block `|E|`, and LSQR,
LSMR and CGLS use GMRES's signed preconditioner `C⁻¹ P⁻¹ R⁻¹`.
"""
struct SymSplitMinresIterator end
struct SymSplitMinaresIterator end
struct SymSplitMinaresAResidualIterator end
struct SymLsqrIterator end
struct SymLsmrIterator end
struct SymCglsIterator end
backend_package(::Type{SymSplitMinresIterator}) = "Krylov"
backend_package(::Type{SymSplitMinaresIterator}) = "Krylov"
backend_package(::Type{SymSplitMinaresAResidualIterator}) = "Krylov"
backend_package(::Type{SymLsqrIterator}) = "Krylov"
backend_package(::Type{SymLsmrIterator}) = "Krylov"
backend_package(::Type{SymCglsIterator}) = "Krylov"
backend_package(::Type{CglsIterator}) = "Krylov"
backend_package(::Type{SplitMinaresAResidualIterator}) = "Krylov"

# HSL solvers, implemented in the extension loaded by `HSL`.

@enum(HSLOrdering::Int, AMD = 1, METIS = 3,)
@enum(HSLScaling::Int, SCALING_NONE = 0, MC64 = 1, MC77 = 2, MC30 = 4,)

for (name, number) in ((:Ma27Solver, 27), (:Ma57Solver, 57), (:Ma77Solver, 77), (:Ma86Solver, 86), (:Ma97Solver, 97))
    doc = """
        $name

    Select the sparse symmetric indefinite solver MA$number of the HSL library.
    Implemented in the extension loaded by `HSL`.
    """
    @eval begin
        @doc $doc struct $name <: AbstractSolverMarker end
        backend_package(::Type{$name}) = "HSL"
    end
end

"""
    PardisoMKLSolver

Select the sparse symmetric indefinite solver Pardiso of Intel MKL. Implemented in
the extension loaded by `Pardiso`.
"""
struct PardisoMKLSolver <: AbstractSolverMarker end
backend_package(::Type{PardisoMKLSolver}) = "Pardiso"

"""
    PanuaPardisoSolver

Select the sparse symmetric solver of Panua Pardiso, which needs a license.
Implemented in the extension loaded by `Pardiso`. It was called `PardisoSolver`
in MadNLPPardiso; that name is now exported by Pardiso.jl.
"""
struct PanuaPardisoSolver <: AbstractSolverMarker end
backend_package(::Type{PanuaPardisoSolver}) = "Pardiso"

"""
    CUDSSSolver

Select the sparse direct solver cuDSS on NVIDIA GPUs. Implemented in the extension
loaded by CUDACore, cuBLAS, cuSOLVER, cuSPARSE and CUDSS.
"""
struct CUDSSSolver <: AbstractSolverMarker end
backend_package(::Type{CUDSSSolver}) = "CUDA and CUDSS"

"""
    LapackCUDASolver

Select the dense factorizations of cuSOLVER on NVIDIA GPUs. Implemented in the
extension loaded by CUDACore, cuBLAS, cuSOLVER and cuSPARSE.
"""
struct LapackCUDASolver <: AbstractSolverMarker end
backend_package(::Type{LapackCUDASolver}) = "CUDA"

"""
    LapackROCmSolver

Select the dense factorizations of rocSOLVER on AMD GPUs. Implemented in the
extension loaded by AMDGPU.
"""
struct LapackROCmSolver <: AbstractSolverMarker end
backend_package(::Type{LapackROCmSolver}) = "AMDGPU"

"""
    LapackOneMKLSolver

Select the dense factorizations of oneMKL on Intel GPUs. Implemented in the
extension loaded by oneAPI.
"""
struct LapackOneMKLSolver <: AbstractSolverMarker end
backend_package(::Type{LapackOneMKLSolver}) = "oneAPI"

"""
    SDSSolver

Select the sparse direct solver SparseDirectSolver.jl on any GPU, or on the CPU for a host
KKT matrix (`SparseMatrixCSC`). Implemented in the extension loaded by SparseDirectSolver.
"""
struct SDSSolver <: AbstractSolverMarker end
backend_package(::Type{SDSSolver}) = "SparseDirectSolver"
