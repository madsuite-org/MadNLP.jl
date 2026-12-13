"""
    SyevrWorkspace(A)

Allocate the work arrays and eigenvalues for repeated calls to [`syevr!`](@ref)
on real symmetric matrices of the same size and element type (`Float32` or
`Float64`) as `A`. Construction does not read `A`.
"""
struct SyevrWorkspace{T}
    values::Vector{T}
    work::Vector{T}
    iwork::Vector{BlasInt}
end

function SyevrWorkspace(A::StridedMatrix{T}) where {T <: BlasReal}
    n = LAPACK.checksquare(A)
    ws = SyevrWorkspace(Vector{T}(undef, n), Vector{T}(undef, 1), Vector{BlasInt}(undef, 1))
    _syevr!(ws, 'U', A, -one(T), -1, -1)
    resize!(ws.work, _lapack_work_size(ws.work[1]))
    resize!(ws.iwork, ws.iwork[1])
    return ws
end

"""
    syevr!(ws::SyevrWorkspace, uplo, A; abstol = -1) -> values

Compute all eigenvalues of a real symmetric matrix using LAPACK's SYEVR.
`uplo` selects the upper (`'U'`) or lower (`'L'`) triangle of `A`, which
LAPACK uses as scratch. A nonpositive `abstol` selects LAPACK's default
absolute tolerance. The result is sorted in ascending order and is
overwritten by the next call with `ws`.
"""
function syevr!(ws::SyevrWorkspace{T}, uplo::Char, A::StridedMatrix{T}; abstol = -one(T)) where {T}
    _check_eigen_input(A, uplo, length(ws.values))
    _syevr!(ws, uplo, A, T(abstol), length(ws.work), length(ws.iwork))
    return ws.values
end

for (syevr, T) in ((:ssyevr_, :Float32), (:dsyevr_, :Float64))
    @eval function _syevr!(ws::SyevrWorkspace{$T}, uplo, A, abstol, lwork, liwork)
        info = Ref{BlasInt}()
        # With JOBZ = 'N', neither Z nor ISUPPZ is referenced.
        ccall(
            (@blasfunc($syevr), libblastrampoline), Cvoid,
            (
                Ref{UInt8}, Ref{UInt8}, Ref{UInt8}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt},
                Ref{$T}, Ref{$T}, Ref{BlasInt}, Ref{BlasInt}, Ref{$T}, Ref{BlasInt},
                Ptr{$T}, Ptr{$T}, Ref{BlasInt}, Ptr{BlasInt}, Ptr{$T}, Ref{BlasInt},
                Ptr{BlasInt}, Ref{BlasInt}, Ref{BlasInt}, Clong, Clong, Clong,
            ),
            'N', 'A', uplo, size(A, 1), A, _lapack_lda(A), zero($T), zero($T),
            0, 0, abstol, Ref{BlasInt}(), ws.values, C_NULL, 1, C_NULL,
            ws.work, lwork, ws.iwork, liwork, info, 1, 1, 1,
        )
        LAPACK.chklapackerror(info[])
        return
    end
end
