module MadCoreKrylovExt

import MadCore
import Krylov
for name in MadCore.public_names()
    @eval import MadCore: $name
end
import Base: @kwdef, copyto!, size
import LinearAlgebra: ldiv!, mul!, norm, Symmetric, Adjoint
import SparseArrays: rowvals, nonzeros, nzrange
import MadCore: AbstractIterator, solve_refine!, solve_kkt!
import Printf: @sprintf

include("krylov.jl")
include("symminares.jl")

(::Type{MadCore.KrylovIterator})(kkt; kwargs...) = KrylovState(kkt; kwargs...)
MadCore.default_options(::Type{MadCore.KrylovIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.MinaresIterator})(kkt; kwargs...) = MinaresState(kkt; kwargs...)
MadCore.default_options(::Type{MadCore.MinaresIterator}, tol) = MadCore.default_options(MinaresState, tol)
(::Type{MadCore.SymMinaresIterator})(kkt; kwargs...) = SymMinaresState(kkt; kwargs...)
MadCore.default_options(::Type{MadCore.SymMinaresIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.MinresIterator})(kkt; kwargs...) = MinaresState(kkt; method = :minres, kwargs...)
(::Type{MadCore.SplitMinresIterator})(kkt; kwargs...) = MinaresState(kkt; method = :split_minres, kwargs...)
(::Type{MadCore.SplitMinaresIterator})(kkt; kwargs...) = MinaresState(kkt; method = :split_minares, kwargs...)
(::Type{MadCore.LsqrIterator})(kkt; kwargs...) = MinaresState(kkt; method = :lsqr, kwargs...)
(::Type{MadCore.LsmrIterator})(kkt; kwargs...) = MinaresState(kkt; method = :lsmr, kwargs...)
(::Type{MadCore.CglsIterator})(kkt; kwargs...) = MinaresState(kkt; method = :cgls, kwargs...)
MadCore.default_options(::Type{MadCore.CglsIterator}, tol) = MadCore.default_options(KrylovState, tol)
MadCore.default_options(::Type{MadCore.LsqrIterator}, tol) = MadCore.default_options(KrylovState, tol)
MadCore.default_options(::Type{MadCore.LsmrIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SplitMinaresAResidualIterator})(kkt; kwargs...) = MinaresState(kkt; method = :split_minares_ar, kwargs...)
MadCore.default_options(::Type{MadCore.SplitMinaresAResidualIterator}, tol) = MadCore.default_options(KrylovState, tol)
MadCore.default_options(::Type{MadCore.SplitMinresIterator}, tol) = MadCore.default_options(KrylovState, tol)
MadCore.default_options(::Type{MadCore.SplitMinaresIterator}, tol) = MadCore.default_options(KrylovState, tol)
MadCore.default_options(::Type{MadCore.MinresIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymMinresIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :minres, kwargs...)
MadCore.default_options(::Type{MadCore.SymMinresIterator}, tol) = MadCore.default_options(KrylovState, tol)

(::Type{MadCore.SymSplitMinresIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :split_minres, kwargs...)
MadCore.default_options(::Type{MadCore.SymSplitMinresIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymSplitMinaresIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :split_minares, kwargs...)
MadCore.default_options(::Type{MadCore.SymSplitMinaresIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymSplitMinaresAResidualIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :split_minares_ar, kwargs...)
MadCore.default_options(::Type{MadCore.SymSplitMinaresAResidualIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymLsqrIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :lsqr, kwargs...)
MadCore.default_options(::Type{MadCore.SymLsqrIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymLsmrIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :lsmr, kwargs...)
MadCore.default_options(::Type{MadCore.SymLsmrIterator}, tol) = MadCore.default_options(KrylovState, tol)
(::Type{MadCore.SymCglsIterator})(kkt; kwargs...) = SymMinaresState(kkt; method = :cgls, kwargs...)
MadCore.default_options(::Type{MadCore.SymCglsIterator}, tol) = MadCore.default_options(KrylovState, tol)

end # module
