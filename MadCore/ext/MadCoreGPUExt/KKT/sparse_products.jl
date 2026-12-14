#=
    Sparse products for element types the vendor libraries do not support

    cuSPARSE and rocSPARSE multiply BLAS types only; with a real bits type such as MultiFloats'
    Float32x2 the product would fall back to LinearAlgebra's scalar loop. These kernels compute
    `A x` through a compressed row view of the same nonzeros (no atomics, which such types lack)
    and `Aᵀ x` per column. The row view depends only on the sparsity structure; it is built once
    per `colptr` array and kept for the session.
=#

struct RowView{VI}
    rowptr::VI
    colidx::VI
    perm::VI        # the k-th entry in row order is nzval[perm[k]]
end
const ROW_VIEWS = IdDict{Any, Any}()

function row_view(colptr::AbstractGPUVector{Ti}, rowval, dims) where {Ti}
    return get!(ROW_VIEWS, colptr) do
        m, n = dims
        cp, rv = Array(colptr), Array(rowval)
        positions = SparseMatrixCSC(m, n, cp, rv, collect(Ti, 1:length(rv)))
        rows = copy(transpose(positions))
        device(v) = copyto!(similar(colptr, Ti, length(v)), Ti.(v))
        RowView(device(rows.colptr), device(rows.rowval), device(rows.nzval))
    end::RowView{typeof(colptr)}
end

@kernel function rows_mul_kernel!(y, @Const(rowptr), @Const(colidx), @Const(perm), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    i = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in rowptr[i]:(rowptr[i + 1] - 1)
        s += nzval[perm[k]] * x[colidx[k]]
    end
    @inbounds y[i] = beta0 ? alpha * s : alpha * s + beta * y[i]
end

@kernel function columns_mul_kernel!(y, @Const(colptr), @Const(rowval), @Const(nzval), @Const(x), alpha, beta, beta0::Bool)
    j = @index(Global)
    s = zero(eltype(y))
    @inbounds for k in colptr[j]:(colptr[j + 1] - 1)
        s += nzval[k] * x[rowval[k]]
    end
    @inbounds y[j] = beta0 ? alpha * s : alpha * s + beta * y[j]
end

function MadCore._csc_mul!(y::AbstractVector{T}, tA::AbstractChar, colptr, rowval, nzval, dims, x, alpha::Number, beta::Number) where {T}
    m, n = dims
    backend = get_backend(y)
    if tA == 'N'
        m == 0 && return y
        rv = row_view(colptr, rowval, dims)
        rows_mul_kernel!(backend)(y, rv.rowptr, rv.colidx, rv.perm, nzval, x, T(alpha), T(beta), iszero(beta); ndrange = m)
    elseif tA == 'T' || tA == 'C'
        n == 0 && return y
        columns_mul_kernel!(backend)(y, colptr, rowval, nzval, x, T(alpha), T(beta), iszero(beta); ndrange = n)
    else
        throw(ArgumentError("unsupported operation $tA on a sparse matrix with element type $T"))
    end
    return y
end

# The element types the vendor sparse libraries multiply (cuSPARSE, rocSPARSE, oneMKL).
const VendorSparseEltype = Union{Float16, Float32, Float64, ComplexF32, ComplexF64}

"""
    CSCKernelOperator

A GPU sparse matrix in compressed columns, or its transpose, applied by `MadCore._csc_mul!`:
the operator the sparse KKT systems use (`MadCore.operator`) for element types the vendor
library does not multiply.
"""
struct CSCKernelOperator{M}
    A::M
    transa::Char
end
function LinearAlgebra.mul!(y::AbstractVector, op::CSCKernelOperator, x::AbstractVector, alpha::Number, beta::Number)
    A = op.A
    return MadCore._csc_mul!(y, op.transa, A.colPtr, A.rowVal, A.nzVal, size(A), x, alpha, beta)
end
LinearAlgebra.mul!(y::AbstractVector, op::CSCKernelOperator, x::AbstractVector) = mul!(y, op, x, true, false)

# A GPU sparse matrix of an element type the vendor library multiplies keeps the vendor product
# (through KrylovPreconditioners' operator when it is loaded); any other element type is applied
# by MadCore's kernels.
function MadCore.operator(A::AbstractGPUSparseMatrixCSC{T}, transa::Char) where {T}
    T <: VendorSparseEltype && return invoke(MadCore.operator, Tuple{AbstractSparseMatrix, Char}, A, transa)
    return CSCKernelOperator(A, transa)
end
