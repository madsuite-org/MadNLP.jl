# The sparse matrix of this backend, built by the sparse KKT systems of MadCore.
function MadCore._get_sparse_csc(dims, colptr::ROCVector, rowval, nzval)
    return rocSPARSE.ROCSparseMatrixCSC(colptr, rowval, nzval, dims)
end

# rocSPARSE multiplies BLAS types only. For the other real types (MultiFloats' Float32x2) the product
# runs on the kernels of MadCore's GPU extension (`MadCore._csc_mul!`). LinearAlgebra routes
# `mul!(y, A, x, α, β)` and its adjoint and transpose forms through `mul!(y, tA, A, x, α, β)`, where
# rocSPARSE adds its methods. The second method hands rocSPARSE's own real types back to rocSPARSE,
# so that the first is not ambiguous with them.
function LinearAlgebra.mul!(
        y::ROCVector{T}, tA::AbstractChar, A::rocSPARSE.ROCSparseMatrixCSC{T}, x::rocSPARSE.DenseROCVector{T},
        alpha::Number, beta::Number,
    ) where {T <: AbstractFloat}
    return MadCore._csc_mul!(y, tA, A.colPtr, A.rowVal, A.nzVal, size(A), x, alpha, beta)
end
function LinearAlgebra.mul!(
        y::ROCVector{T}, tA::AbstractChar, A::rocSPARSE.ROCSparseMatrixCSC{T}, x::rocSPARSE.DenseROCVector{T},
        alpha::Number, beta::Number,
    ) where {T <: Union{Float32, Float64}}
    return invoke(
        LinearAlgebra.mul!,
        Tuple{ROCVector{T}, AbstractChar, rocSPARSE.ROCSparseMatrix{T}, rocSPARSE.DenseROCVector{T}, Number, Number},
        y, tA, A, x, alpha, beta,
    )
end
