# The sparse matrix of this backend, built by the sparse KKT systems of MadCore.
function MadCore._get_sparse_csc(dims, colptr::CuVector, rowval, nzval)
    return cuSPARSE.CuSparseMatrixCSC(colptr, rowval, nzval, dims)
end

# cuSPARSE multiplies BLAS types only. For the other real types (MultiFloats' Float32x2) the product
# runs on the kernels of MadCore's GPU extension (`MadCore._csc_mul!`). LinearAlgebra routes
# `mul!(y, A, x, α, β)` and its adjoint and transpose forms through `mul!(y, tA, A, x, α, β)`, where
# cuSPARSE adds its methods. The second method hands cuSPARSE's own real types back to cuSPARSE, so
# that the first is not ambiguous with them.
function LinearAlgebra.mul!(
        y::CuVector{T}, tA::AbstractChar, A::cuSPARSE.CuSparseMatrixCSC{T}, x::cuSPARSE.DenseCuVector{T},
        alpha::Number, beta::Number,
    ) where {T <: AbstractFloat}
    return MadCore._csc_mul!(y, tA, A.colPtr, A.rowVal, A.nzVal, size(A), x, alpha, beta)
end
function LinearAlgebra.mul!(
        y::CuVector{T}, tA::AbstractChar, A::cuSPARSE.CuSparseMatrixCSC{T}, x::cuSPARSE.DenseCuVector{T},
        alpha::Number, beta::Number,
    ) where {T <: Union{Float16, Float32, Float64}}
    return invoke(
        LinearAlgebra.mul!,
        Tuple{CuVector{T}, AbstractChar, cuSPARSE.CuSparseMatrix{T}, cuSPARSE.DenseCuVector{T}, Number, Number},
        y, tA, A, x, alpha, beta,
    )
end
