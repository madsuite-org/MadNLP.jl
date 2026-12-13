# The sparse matrix of this backend, built by the sparse KKT systems of MadCore.
function MadCore._get_sparse_csc(dims, colptr::CuVector, rowval, nzval)
    return cuSPARSE.CuSparseMatrixCSC(colptr, rowval, nzval, dims)
end

#=
    Sparse products for element types cuSPARSE does not support

    cuSPARSE multiplies BLAS types only; a real bits type such as MultiFloats' Float32x2 would
    fall back to LinearAlgebra's scalar loop. These kernels compute `A x` through a compressed
    row view of the same nonzeros (no atomics, which such types lack) and `Aᵀ x` per column.
    The row view depends only on the sparsity structure; it is built once per `colPtr`.
=#

struct _RowView{VI}
    rowptr::VI
    colidx::VI
    perm::VI        # the k-th entry in row order is nzVal[perm[k]]
end
const _ROW_VIEWS = IdDict{Any, Any}()
function _row_view(A::cuSPARSE.CuSparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    return get!(_ROW_VIEWS, A.colPtr) do
        m, n = size(A)
        cp, rv = Array(A.colPtr), Array(A.rowVal)
        nz = length(rv)
        cnt = zeros(Int, m + 1)
        for k in 1:nz
            cnt[rv[k] + 1] += 1
        end
        rowptr = cumsum(cnt) .+ 1
        next = rowptr[1:m]
        colidx = Vector{Ti}(undef, nz); perm = Vector{Ti}(undef, nz)
        for j in 1:n, k in cp[j]:(cp[j + 1] - 1)
            i = rv[k]
            colidx[next[i]] = j; perm[next[i]] = k
            next[i] += 1
        end
        _RowView(CuVector{Ti}(Ti.(rowptr)), CuVector{Ti}(colidx), CuVector{Ti}(perm))
    end::_RowView{CuVector{Ti, CUDACore.DeviceMemory}}
end

@kernel function _rows_mul_kernel!(y, @Const(rowptr), @Const(colidx), @Const(perm), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    i = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        s += nzval[perm[k]] * x[colidx[k]]
    end
    @inbounds y[i] = beta0 ? alpha * s : alpha * s + beta * y[i]
end

@kernel function _columns_mul_kernel!(y, @Const(colptr), @Const(rowval), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    j = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in colptr[j]:(colptr[j + 1] - 1)
        s += nzval[k] * x[rowval[k]]
    end
    @inbounds y[j] = beta0 ? alpha * s : alpha * s + beta * y[j]
end

# LinearAlgebra routes `mul!(y, A, x, α, β)` and its adjoint/transpose forms through
# `mul!(y, tA, A, x, α, β)`, where cuSPARSE adds its methods for `SpMatMulFloat` element types.
# The method below covers the other real types; the tie-break after it hands cuSPARSE's own
# real types back to cuSPARSE, so neither is ambiguous with cuSPARSE's method.
function LinearAlgebra.mul!(y::CuVector{T}, tA::AbstractChar, A::cuSPARSE.CuSparseMatrixCSC{T}, x::cuSPARSE.DenseCuVector{T},
                            alpha::Number, beta::Number) where {T <: AbstractFloat}
    if tA == 'N'
        size(A, 1) == 0 && return y
        rv = _row_view(A)
        _rows_mul_kernel!(CUDABackend())(y, rv.rowptr, rv.colidx, rv.perm, A.nzVal, x, T(alpha), T(beta), iszero(beta);
                                         ndrange = size(A, 1))
    elseif tA == 'T' || tA == 'C'
        size(A, 2) == 0 && return y
        _columns_mul_kernel!(CUDABackend())(y, A.colPtr, A.rowVal, A.nzVal, x, T(alpha), T(beta), iszero(beta);
                                            ndrange = size(A, 2))
    else
        throw(ArgumentError("unsupported operation $tA on a sparse matrix with element type $T"))
    end
    return y
end
function LinearAlgebra.mul!(y::CuVector{T}, tA::AbstractChar, A::cuSPARSE.CuSparseMatrixCSC{T}, x::cuSPARSE.DenseCuVector{T},
                            alpha::Number, beta::Number) where {T <: Union{Float16, Float32, Float64}}
    return invoke(LinearAlgebra.mul!,
                  Tuple{CuVector{T}, AbstractChar, cuSPARSE.CuSparseMatrix{T}, cuSPARSE.DenseCuVector{T}, Number, Number},
                  y, tA, A, x, alpha, beta)
end
