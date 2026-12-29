######################################################
##### GPU wrappers for SparseCondensedKKTSystem  #####
######################################################

# GPU sparse functions dispatching on AbstractGPUVector / AbstractGPUArray. The
# sparse helpers of MadCore (transfer!, nzval, get_tril_to_full, _sym_length) are
# generic over the GPU sparse matrices; the backends only build their sparse
# matrix type (`_get_sparse_csc`).

#=
    MadCore.transfer! (COO to CSC): the accumulation into the CSC nonzeros
=#

# Scatter COO values into CSC nonzeros, accumulating duplicates (as the CPU `coo_to_csc_values!`:
# `nzval[map[k]] += V[k]`). The COO of the augmented KKT system has duplicate (i, i) entries
# (primal-dual diagonal and Hessian diagonal) that must be summed, so a non-accumulating
# scatter (`copyto!` into a view) would drop all but one of each group.
#
# Deterministic: the COO sources are grouped by destination CSC slot once and one thread sums
# each group with `_transfer_to_csc_kernel!`. `coo_to_csc` has the grouping and stores it here for
# the lifetime of the CSC map; for a map that comes from elsewhere it is computed at first use.
#
# The cache must not keep the map alive: it is keyed by `objectid(cscmap)` (a GPU array cannot
# be a hash key, hashing it reads its elements, and an IdDict key is held strongly), so the dict
# references no array and the map's finalizer evicts the entry. A finalizer must not block on
# the lock, so when the lock is taken it re-registers itself and retries later.
const _TRANSFER_GROUPING = Dict{UInt, Any}()
const _TRANSFER_GROUPING_LOCK = ReentrantLock()

function _evict_grouping(m)
    if trylock(_TRANSFER_GROUPING_LOCK)
        try
            delete!(_TRANSFER_GROUPING, objectid(m))
        finally
            unlock(_TRANSFER_GROUPING_LOCK)
        end
    else
        finalizer(_evict_grouping, m)
    end
    return
end

# The sorted (destination slot, COO source) pairs with 32-bit indices, the ones the value
# transfers read: half the memory traffic of `Int` pairs.
_compact_sources(ptr) = map(p -> (Int32(p[1]), Int32(p[2])), ptr)

function _csc_grouping(cscmap::AbstractVector)
    key = objectid(cscmap)
    lock(_TRANSFER_GROUPING_LOCK)
    try
        cached = get(_TRANSFER_GROUPING, key, nothing)
        cached === nothing || return cached
    finally
        unlock(_TRANSFER_GROUPING_LOCK)
    end
    zvals = similar(cscmap, Int, length(cscmap))
    zvals .= 1:length(cscmap)
    ptr = map((s, k) -> (Int(s), k), cscmap, zvals)   # (destination CSC slot, COO source)
    length(ptr) > 0 && MadCore._sort_tuples!(ptr)     # group by destination slot
    ptrptr = MadCore.getptr(ptr; by = (a, b) -> a[1] != b[1])
    return _store_grouping!(cscmap, (_compact_sources(ptr), ptrptr))
end

function _store_grouping!(cscmap, grouping)
    lock(_TRANSFER_GROUPING_LOCK)
    try
        _TRANSFER_GROUPING[objectid(cscmap)] = grouping
    finally
        unlock(_TRANSFER_GROUPING_LOCK)
    end
    finalizer(_evict_grouping, cscmap)
    return grouping
end

function MadCore.coo_to_csc_values!(nzval::AbstractGPUVector, V, cscmap)
    ptr, ptrptr = _csc_grouping(cscmap)
    fill!(nzval, zero(eltype(nzval)))
    if length(ptrptr) > 1
        backend = get_backend(nzval)
        _transfer_to_csc_kernel!(backend)(nzval, ptr, ptrptr, V; ndrange = length(ptrptr) - 1)
        synchronize(backend)
    end
    return nzval
end

#=
    MadCore.mul! with SparseCondensedKKTSystem + GPU
=#

function MadCore.mul!(
        w::MadCore.AbstractKKTVector{T, VT},
        kkt::MadCore.SparseCondensedKKTSystem,
        x::MadCore.AbstractKKTVector,
        alpha = one(T),
        beta = zero(T),
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    m = size(kkt.jt_csc, 2)
    ns = length(kkt.ind_ineq)

    # Decompose results
    xx = view(MadCore.full(x), 1:n)
    xs = view(MadCore.full(x), (n + 1):(n + ns))
    xz = view(MadCore.full(x), (n + ns + 1):(n + ns + m))

    # Decompose buffers
    wx = view(MadCore.full(w), 1:n)
    ws = view(MadCore.full(w), (n + 1):(n + ns))
    wz = view(MadCore.full(w), (n + ns + 1):(n + ns + m))

    MadCore.mul!(wx, MadCore.hess_op(kkt), xx, alpha, beta)
    MadCore.mul!(wx, MadCore.hess_op(kkt, 'T'), xx, alpha, one(T))
    MadCore.mul!(wx, MadCore.jac_op(kkt, 'T'), xz, alpha, one(T))
    if !isempty(kkt.ext.diag_map_to)
        backend = get_backend(MadCore.full(w))
        _diag_operation_kernel!(backend)(
            wx,
            kkt.hess_com.nzVal,
            xx,
            alpha,
            kkt.ext.diag_map_to,
            kkt.ext.diag_map_fr;
            ndrange = length(kkt.ext.diag_map_to),
        )
    end

    MadCore.mul!(wz, MadCore.jac_op(kkt), xx, alpha, beta)
    ws .= beta .* ws .- alpha .* @inbounds(view(xz, kkt.ind_ineq))
    @inbounds(view(wz, kkt.ind_ineq)) .-= alpha .* xs
    return MadCore.kktmul!(
        w,
        x,
        kkt.reg,
        kkt.du_diag,
        kkt.l_lower,
        kkt.u_lower,
        kkt.l_diag,
        kkt.u_diag,
        alpha,
        beta,
    )
end

#=
    MadCore.mul! with SparseKKTSystem + GPU

    The core method applies Symmetric(hess_com, :L), which cuSPARSE does not
    support (CUSPARSE_STATUS_NOT_SUPPORTED). Do the symmetric product as
    L*x + Lᵀ*x minus the double-counted diagonal, as in the condensed path.
=#
function MadCore.mul!(
        w::MadCore.AbstractKKTVector{T, VT},
        kkt::MadCore.SparseKKTSystem{T, VT, MT, QN},
        x::MadCore.AbstractKKTVector,
        alpha = one(T),
        beta = zero(T),
    ) where {T, VT <: AbstractGPUVector{T}, MT, QN <: MadCore.ExactHessian}
    n = size(kkt.hess_com, 1)
    wx = MadCore.primal(w)
    xx = MadCore.primal(x)
    wz = MadCore.dual(w)
    xz = MadCore.dual(x)

    # symmetric Hessian block: Symmetric(hess_com, :L) * xx
    MadCore.mul!(wx, MadCore.hess_op(kkt), xx, alpha, beta)
    MadCore.mul!(wx, MadCore.hess_op(kkt, 'T'), xx, alpha, one(T))
    backend = get_backend(wx)
    _sub_tril_diag_kernel!(backend)(
        wx,
        kkt.hess_com.colPtr,
        kkt.hess_com.rowVal,
        kkt.hess_com.nzVal,
        xx,
        alpha;
        ndrange = n,
    )

    # Jacobian coupling
    MadCore.mul!(wx, kkt.jac_com', xz, alpha, one(T))
    MadCore.mul!(wz, kkt.jac_com, xx, alpha, beta)

    return MadCore.kktmul!(
        w,
        x,
        kkt.reg,
        kkt.du_diag,
        kkt.l_lower,
        kkt.u_lower,
        kkt.l_diag,
        kkt.u_diag,
        alpha,
        beta,
    )
end

function MadCore.mul_hess_blk!(
        wx::VT,
        kkt::MadCore.SparseCondensedKKTSystem,
        t,
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    wxx = @view(wx[1:n])
    tx = @view(t[1:n])

    MadCore.mul!(wxx, kkt.hess_com, tx, one(T), zero(T))
    MadCore.mul!(wxx, kkt.hess_com', tx, one(T), one(T))
    if !isempty(kkt.ext.diag_map_to)
        backend = get_backend(wx)
        _diag_operation_kernel!(backend)(
            wxx,
            kkt.hess_com.nzVal,
            tx,
            one(T),
            kkt.ext.diag_map_to,
            kkt.ext.diag_map_fr;
            ndrange = length(kkt.ext.diag_map_to),
        )
    end

    fill!(@view(wx[(n + 1):end]), 0)
    wx .+= t .* kkt.pr_diag
    return
end

# SparseKKTSystem has no `ext`; subtract the double-counted diagonal directly
# from the tril CSC (see the GPU mul! above).
function MadCore.mul_hess_blk!(
        wx::VT,
        kkt::MadCore.SparseKKTSystem,
        t,
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    wxx = @view(wx[1:n])
    tx = @view(t[1:n])

    MadCore.mul!(wxx, kkt.hess_com, tx, one(T), zero(T))
    MadCore.mul!(wxx, kkt.hess_com', tx, one(T), one(T))
    backend = get_backend(wx)
    _sub_tril_diag_kernel!(backend)(
        wxx,
        kkt.hess_com.colPtr,
        kkt.hess_com.rowVal,
        kkt.hess_com.nzVal,
        tx,
        one(T);
        ndrange = n,
    )

    fill!(@view(wx[(n + 1):end]), 0)
    wx .+= t .* kkt.pr_diag
    return
end

#=
    get_sparse_condensed_ext
=#

function MadCore.get_sparse_condensed_ext(
        ::Type{VT},
        hess_com,
        jptr,
        jt_map,
        hess_map,
    ) where {T, VT <: AbstractGPUVector{T}}
    hess_com_ptr, hess_com_ptrptr = _csc_grouping(hess_map)
    jt_csc_ptr, jt_csc_ptrptr = _csc_grouping(jt_map)
    jptrptr = MadCore.getptr(jptr, by = (i, j) -> i[1] != j[1])

    diag_map_to, diag_map_fr = get_diagonal_mapping(hess_com.colPtr, hess_com.rowVal)

    return (
        jptrptr = jptrptr,
        hess_com_ptr = _compact_sources(hess_com_ptr),
        hess_com_ptrptr = hess_com_ptrptr,
        jt_csc_ptr = _compact_sources(jt_csc_ptr),
        jt_csc_ptrptr = jt_csc_ptrptr,
        diag_map_to = diag_map_to,
        diag_map_fr = diag_map_fr,
    )
end

#=
    get_diagonal_mapping
=#

function get_diagonal_mapping(colptr, rowval)
    nnz = length(rowval)
    if nnz == 0
        return similar(colptr, 0), similar(colptr, 0)
    end
    # `similar` + `map!` keeps the mask concretely typed: `map` over the two views is only
    # inferred as an abstract GPU array, and code compiled for abstract arrays here is
    # invalidated whenever a package adds a `getindex` method.
    mask = similar(colptr, Bool, length(colptr) - 1)
    map!(
        (x, y) -> ((x <= nnz) && (x != y)),
        mask,
        @view(colptr[1:(end - 1)]),
        @view(colptr[2:end])
    )
    # `findall` is not inferred to a concrete array type either; assert the vector type
    # it returns.
    IV = typeof(similar(colptr, Int, 0))
    inds1 = findall(mask)::IV
    if length(inds1) == 0
        return similar(rowval, 0), similar(colptr, 0)
    end
    ptrs = colptr[inds1]
    rows = rowval[ptrs]
    inds2 = findall(inds1 .== rows)::IV
    if length(inds2) == 0
        return similar(rows, 0), similar(ptrs, 0)
    end

    return rows[inds2], ptrs[inds2]
end

#=
    MadCore._first_and_last_col
=#

function MadCore._first_and_last_col(sym2::AbstractGPUVector, ptr2)
    @allowscalar begin
        first = sym2[1][2]
        last = sym2[ptr2[end]][2]
    end
    return (first, last)
end

#=
    MadCore._set_colptr!
=#

function MadCore._set_colptr!(colptr::AbstractGPUVector, ptr2, sym2, guide)
    if length(ptr2) > 1 # otherwise error is thrown
        backend = get_backend(colptr)
        _set_colptr_kernel!(backend)(
            colptr,
            sym2,
            ptr2,
            guide;
            ndrange = length(ptr2) - 1,
        )
    end
    return
end

#=
    MadCore.tril_to_full! (dense GPU matrix version)
=#

function MadCore.tril_to_full!(dense::AbstractGPUMatrix{T}) where {T}
    backend = get_backend(dense)
    _tril_to_full_kernel!(backend)(dense; ndrange = size(dense))
    return
end

#=
    MadCore.force_lower_triangular!
=#

function MadCore.force_lower_triangular!(I::AbstractGPUVector{T}, J) where {T}
    if !isempty(I)
        backend = get_backend(I)
        _force_lower_triangular_kernel!(backend)(I, J; ndrange = length(I))
    end
    return
end

#=
    MadCore.update_con_scale_sparse!
=#

function MadCore.update_con_scale_sparse!(
        con_scale::VT,
        jac_I,
        jac_buffer,
    ) where {T, VT <: AbstractGPUVector{T}}
    ind_jac = adapt(get_backend(jac_I), collect(1:length(jac_I)))
    inds = map((i, j) -> (i, j), jac_I, ind_jac)
    !isempty(inds) && MadCore._sort_tuples!(inds)
    ptr = MadCore.getptr(inds; by = ((x1, x2), (y1, y2)) -> x1 != y1)
    if length(ptr) > 1
        backend = get_backend(con_scale)
        _set_con_scale_sparse_kernel!(backend)(
            con_scale,
            ptr,
            inds,
            jac_I,
            jac_buffer;
            ndrange = length(ptr) - 1,
        )
    end
    return
end

#=
    MadCore.coo_to_csc
=#

# The entries of the COO are many more than the distinct positions (a Hessian of ExaModels has about
# 14 entries per nonzero), so they are not sorted. A hash table on the device finds the distinct
# positions, and only these are ordered, column by column. The pattern, the map and the grouping
# of the entries are those that sorting all the entries by (column, row, index) gives.
function MadCore.coo_to_csc(
        coo::MadCore.SparseMatrixCOO{T, I, VT, VI},
    ) where {T, I, VT <: AbstractGPUArray, VI <: AbstractGPUArray}
    n_entries = length(coo.I)
    n_entries <= 2^30 || error("a sparse matrix of $n_entries entries is too large for 32-bit indices")
    colptr, rowval, rank, slot = _csc_pattern(coo.I, coo.J, size(coo, 2))
    cscmap = similar(coo.I, Int, n_entries)
    entries, groupptr = _group_entries!(cscmap, rank, slot, length(rowval))
    _store_grouping!(cscmap, (_compact_sources(_with_destination(entries, cscmap)), groupptr))

    csc = MadCore._get_sparse_csc(size(coo), colptr, rowval, similar(coo.V, T, length(rowval)))
    return csc, cscmap
end

_zeros32(v, n) = fill!(similar(v, Int32, n), zero(Int32))

# The distinct positions of the entries (I[k], J[k]) as `colptr` and `rowval`. Entry k is nonzero `rank[slot[k]]`.
function _csc_pattern(I, J, n_cols)
    backend = get_backend(I)
    n_entries = length(I)
    table = _zeros32(I, nextpow(2, max(2, n_entries)))
    slot = similar(I, Int32, n_entries)
    colptr = _zeros32(I, n_cols + 1)
    if n_entries > 0
        _hash_insert_kernel!(backend)(table, slot, I, J; ndrange = n_entries)
        _count_columns_kernel!(backend)(colptr, table, J; ndrange = length(table))
    end
    _counts_to_ptr!(colptr)
    rowval = similar(I, Int32, Int(@allowscalar colptr[end]) - 1)
    rank = similar(table)
    if n_entries > 0
        _place_rows_kernel!(backend)(rowval, copy(colptr), table, I, J; ndrange = length(table))
        _sort_groups!(rowval, colptr)
        _rank_slots_kernel!(backend)(rank, table, colptr, rowval, I, J; ndrange = length(table))
    end
    return colptr, rowval, rank, slot
end

# The nonzero of every entry into `map`, and the entries grouped by nonzero, in increasing order in each group.
function _group_entries!(map, rank, slot, n_positions)
    backend = get_backend(slot)
    n_entries = length(slot)
    entries = similar(slot)
    groupptr = _zeros32(slot, n_positions + 1)
    n_entries > 0 && _map_entries_kernel!(backend)(map, groupptr, rank, slot; ndrange = n_entries)
    _counts_to_ptr!(groupptr)
    if n_entries > 0
        _place_entries_kernel!(backend)(entries, copy(groupptr), map; ndrange = n_entries)
        _sort_groups!(entries, groupptr)
    end
    return entries, groupptr
end

# the (destination slot, COO source) pairs of the grouped sources
_with_destination(entries, cscmap) = map((s, k) -> (s % Int32, k), cscmap[entries], entries)

# pointers from the counts stored one position to the right of their group
function _counts_to_ptr!(ptr)
    cumsum!(ptr, ptr)
    ptr .+= one(eltype(ptr))
    return ptr
end

# Sort `values[ptr[g]:ptr[g + 1] - 1]` for every group g. One thread sorts a group, unless some group
# is long: then the pairs (group, value), which have the same order, are sorted together.
const _LONG_GROUP = 512
function _sort_groups!(values, ptr)
    n_groups = length(ptr) - 1
    (n_groups == 0 || length(values) == 0) && return values
    longest = mapreduce(-, max, @view(ptr[2:end]), @view(ptr[1:(end - 1)]); init = zero(eltype(ptr)))
    if longest <= _LONG_GROUP
        _sort_short_groups_kernel!(get_backend(values))(values, ptr; ndrange = n_groups)
    else
        keys = similar(values, UInt64)
        _group_keys_kernel!(get_backend(values))(keys, values, ptr; ndrange = n_groups)
        MadCore._sort_tuples!(keys)
        values .= (keys .& 0xffffffff) .% Int32
    end
    return values
end

#=
    MadCore.count_rows
=#

function MadCore.count_rows(I::AbstractGPUVector, m)
    counts = fill!(similar(I, Int32, m), zero(Int32))
    length(I) > 0 && _count_rows_kernel!(get_backend(I))(counts, I; ndrange = length(I))
    return counts
end

#=
    MadCore.build_condensed_aug_coord!
=#

# the condensed block into `aug` from the Jacobian columns `Jt` and the diagonal `D`
function MadCore.build_condensed_aug_coord!(
        kkt::MadCore.AbstractCondensedKKTSystem{T, VT}, aug, Jt, D,
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(aug), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.hptr) > 0
        _transfer_hessian_kernel!(backend)(
            nonzeros(aug),
            kkt.hptr,
            nonzeros(kkt.hess_com);
            ndrange = length(kkt.hptr),
        )
    end
    if length(kkt.dptr) > 0
        _transfer_hessian_kernel!(backend)(
            nonzeros(aug),
            kkt.dptr,
            kkt.pr_diag;
            ndrange = length(kkt.dptr),
        )
    end
    if length(kkt.ext.jptrptr) > 1 # otherwise error is thrown
        _transfer_jtsj_kernel!(backend)(
            nonzeros(aug),
            kkt.jptr,
            kkt.ext.jptrptr,
            nonzeros(Jt),
            D;
            ndrange = length(kkt.ext.jptrptr) - 1,
        )
    end
    return
end

#=
    MadCore.compress_hessian!
=#

function MadCore.compress_hessian!(
        kkt::MadCore.SparseCondensedKKTSystem{T, VT},
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(kkt.hess_com), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.ext.hess_com_ptrptr) > 1
        _transfer_to_csc_kernel!(backend)(
            nonzeros(kkt.hess_com),
            kkt.ext.hess_com_ptr,
            kkt.ext.hess_com_ptrptr,
            kkt.hess_raw.V;
            ndrange = length(kkt.ext.hess_com_ptrptr) - 1,
        )
    end
    return
end

#=
    MadCore.compress_jacobian!
=#

function MadCore.compress_jacobian!(
        kkt::MadCore.SparseCondensedKKTSystem{T, VT},
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(kkt.jt_csc), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.ext.jt_csc_ptrptr) > 1 # otherwise error is thrown
        _transfer_to_csc_kernel!(backend)(
            nonzeros(kkt.jt_csc),
            kkt.ext.jt_csc_ptr,
            kkt.ext.jt_csc_ptrptr,
            kkt.jt_coo.V;
            ndrange = length(kkt.ext.jt_csc_ptrptr) - 1,
        )
    end
    return
end

#=
    MadCore._build_condensed_aug_symbolic_hess
=#

function MadCore._build_condensed_aug_symbolic_hess(
        H,
        sym,
        sym2::AbstractGPUVector,
    )
    if size(H, 2) > 0
        backend = get_backend(sym2)
        _build_condensed_aug_symbolic_hess_kernel!(backend)(
            sym,
            sym2,
            H.colPtr,
            H.rowVal;
            ndrange = size(H, 2),
        )
    end
    return
end

#=
    MadCore._build_condensed_aug_symbolic_jt
=#

function MadCore._build_condensed_aug_symbolic_jt(
        Jt,
        sym,
        sym2::AbstractGPUVector,
    )
    if size(Jt, 2) > 0
        _offsets = map(
            (i, j) -> div((j - i)^2 + (j - i), 2),
            @view(Jt.colPtr[1:(end - 1)]),
            @view(Jt.colPtr[2:end])
        )
        offsets = cumsum(_offsets)
        backend = get_backend(sym2)
        _build_condensed_aug_symbolic_jt_kernel!(backend)(
            sym,
            sym2,
            Jt.colPtr,
            Jt.rowVal,
            offsets;
            ndrange = size(Jt, 2),
        )
    end
    return
end

#=
    MadCore._build_condensed_aug_symbolic
=#

# The result of the generic method. The entries of the condensed matrix (diagonal, Hessian, products of the
# Jacobian) are several times its nonzeros: as in `coo_to_csc`, a hash table finds the distinct positions and
# only these are sorted.
function MadCore._build_condensed_aug_symbolic(V::AbstractGPUVector, H::MadCore.AbstractSparseMatrix, Jt)
    n, nh, nj = size(H, 2), nnz(H), nnz(Jt)
    backend = get_backend(V)
    colptr = MadCore.getcolptr(Jt)
    offsets = cumsum!(similar(V, Int, size(Jt, 2)), map(_products_of_column, @view(colptr[1:(end - 1)]), @view(colptr[2:end])))
    np = nj == 0 ? 0 : @allowscalar offsets[end]
    n_entries = n + nh + np
    # too many for 32-bit indices, or nothing to do
    0 < n_entries <= 2^30 ||
        return invoke(MadCore._build_condensed_aug_symbolic, Tuple{AbstractVector, MadCore.AbstractSparseMatrix, Any}, V, H, Jt)

    I = similar(V, Int32, n_entries)
    J = similar(V, Int32, n_entries)
    diagonal, hessian, products = 1:n, (n + 1):(n + nh), (n + nh + 1):n_entries
    @view(I[diagonal]) .= Int32(1):Int32(n)
    @view(J[diagonal]) .= Int32(1):Int32(n)
    if nh > 0
        copyto!(@view(I[hessian]), MadCore.rowvals(H))
        _expand_columns_kernel!(backend)(@view(J[hessian]), MadCore.getcolptr(H); ndrange = n)
    end
    sources = similar(V, NTuple{3, Int32}, np)
    if np > 0
        cols = similar(V, Int32, nj)
        _expand_columns_kernel!(backend)(cols, colptr; ndrange = size(Jt, 2))
        _expand_products_kernel!(backend)(
            @view(I[products]), @view(J[products]), sources, cols, colptr, MadCore.rowvals(Jt), offsets; ndrange = nj,
        )
    end

    aug_colptr, aug_rowval, rank, slot = _csc_pattern(I, J, n)
    # the diagonal and the nonzeros of H are in the order of the positions already
    pairs(s) = (r = similar(V, Tuple{Int32, Int32}, length(s)); r .= tuple.(rank[s], Int32(1):Int32(length(s))); r)
    dptr = pairs(@view(slot[diagonal]))
    hptr = pairs(@view(slot[hessian]))
    position = similar(slot, np)
    entries, _ = _group_entries!(position, rank, @view(slot[products]), length(aug_rowval))
    jptr = similar(V, Tuple{Int32, NTuple{3, Int}}, np)
    np > 0 && _gather_products_kernel!(backend)(jptr, entries, position, sources; ndrange = np)

    aug_com = MadCore._get_sparse_csc(size(H), aug_colptr, aug_rowval, similar(V, length(aug_rowval)))
    return aug_com, dptr, hptr, jptr
end

_products_of_column(first, next) = (len = Int(next) - Int(first); (len * (len + 1)) ÷ 2)

#=
    MadCore._build_scale_augmented_system_coo!
=#

function MadCore._build_scale_augmented_system_coo!(dest, src, scaling::AbstractGPUArray, n, m)
    backend = get_backend(scaling)
    _scale_augmented_system_coo_kernel!(backend)(
        dest.V,
        src.I,
        src.J,
        src.V,
        scaling,
        n,
        m;
        ndrange = nnz(src),
    )
    return
end
