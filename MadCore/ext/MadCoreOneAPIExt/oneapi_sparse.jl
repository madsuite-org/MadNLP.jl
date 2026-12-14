# The sparse matrix of this backend, built by the sparse KKT systems of MadCore.
function MadCore._get_sparse_csc(dims, colptr::oneVector, rowval, nzval)
    return oneMKL.oneSparseMatrixCSC(colptr, rowval, nzval, dims)
end

# oneMKL multiplies Float32 and Float64 only. For the other real types (MultiFloats' Float32x2) the
# product runs on the kernels of MadCore's GPU extension (`MadCore._csc_mul!`). LinearAlgebra routes
# `mul!(y, A, x, α, β)` and its adjoint and transpose forms through `generic_matvecmul!`, where oneMKL
# adds its method for Float32 and Float64, which is more specific than this one.
function LinearAlgebra.generic_matvecmul!(
        y::oneVector{T}, tA::AbstractChar, A::oneMKL.oneSparseMatrixCSC{T}, x::oneVector{T},
        alpha::Number, beta::Number,
    ) where {T <: AbstractFloat}
    return MadCore._csc_mul!(y, tA, A.colPtr, A.rowVal, A.nzVal, size(A), x, alpha, beta)
end
