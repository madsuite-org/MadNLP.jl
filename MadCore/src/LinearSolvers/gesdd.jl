"""
    GesddWorkspace(A)

Allocate the work arrays, singular values and singular vectors for repeated
overwrite-mode SVDs of real matrices of the same size and element type
(`Float32` or `Float64`) as `A`. Construction does not read `A`.
"""
struct GesddWorkspace{T, OverwriteU}
    size::Tuple{Int, Int}
    values::Vector{T}
    vectors::Matrix{T}
    work::Vector{T}
    iwork::Vector{BlasInt}
end

function GesddWorkspace(A::StridedMatrix{T}) where {T <: BlasReal}
    m, n = size(A)
    k = min(m, n)
    ws = GesddWorkspace{T, m >= n}(
        size(A), Vector{T}(undef, k), Matrix{T}(undef, k, k),
        Vector{T}(undef, 1), Vector{BlasInt}(undef, 8k),
    )
    _gesdd!(ws, A, -1)
    resize!(ws.work, _lapack_work_size(ws.work[1]))
    return ws
end

"""
    gesdd!(ws::GesddWorkspace, A) -> (U, S, Vt)

Compute the thin divide-and-conquer SVD in LAPACK's overwrite mode, with
`A = U * Diagonal(S) * Vt` for the original matrix. If `A` has at least as
many rows as columns, `U === A`. Otherwise `Vt === A`. The workspace owns
the other singular vectors and the singular values in descending order.
They are overwritten by the next call with `ws`.
"""
function gesdd!(ws::GesddWorkspace{T, OverwriteU}, A::StridedMatrix{T}) where {T, OverwriteU}
    if size(A) != ws.size
        throw(DimensionMismatch("expected a matrix of size $(ws.size), got $(size(A))"))
    end
    LAPACK.chkfinite(A)
    _gesdd!(ws, A, length(ws.work))
    if OverwriteU
        return A, ws.values, ws.vectors
    else
        return ws.vectors, ws.values, A
    end
end

for (gesdd, T) in ((:sgesdd_, :Float32), (:dgesdd_, :Float64))
    @eval function _gesdd!(ws::GesddWorkspace{$T}, A, lwork)
        m, n = size(A)
        ldv = max(1, min(m, n))
        info = Ref{BlasInt}()
        # JOBZ = 'O' references only one of U and VT. It is k × k in both cases.
        ccall(
            (@blasfunc($gesdd), libblastrampoline), Cvoid,
            (
                Ref{UInt8}, Ref{BlasInt}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt}, Ptr{$T},
                Ptr{$T}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt},
                Ptr{BlasInt}, Ref{BlasInt}, Clong,
            ),
            'O', m, n, A, _lapack_lda(A), ws.values, ws.vectors, ldv,
            ws.vectors, ldv, ws.work, lwork, ws.iwork, info, 1,
        )
        LAPACK.chklapackerror(info[])
        return
    end
end
