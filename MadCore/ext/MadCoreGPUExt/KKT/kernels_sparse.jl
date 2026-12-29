####################################################
##### GPU kernels for SparseCondensedKKTSystem #####
####################################################

#=
    _copy_to_map_kernel!
=#

@kernel function _copy_to_map_kernel!(y, p, x)
    i = @index(Global)
    @inbounds y[p[i]] = x[i]
end

#=
    _copy_from_map_kernel!
=#

@kernel function _copy_from_map_kernel!(y, x, p)
    i = @index(Global)
    @inbounds y[i] = x[p[i]]
end

#=
    _csc_to_dense_kernel!
=#

@kernel function _csc_to_dense_kernel!(y, @Const(colptr), @Const(rowval), @Const(nzval))
    col = @index(Global)
    @inbounds for ptr in colptr[col]:(colptr[col + 1] - 1)
        row = rowval[ptr]
        y[row, col] = nzval[ptr]
    end
end

#=
    MadCore._set_colptr!
=#

@kernel function _set_colptr_kernel!(colptr, @Const(sym2), @Const(ptr2), @Const(guide))
    idx = @index(Global)
    @inbounds begin
        i = ptr2[idx + 1]

        (~, prevcol) = sym2[i - 1]
        (row, col) = sym2[i]
        g = guide[i]
        for j in (prevcol + 1):col
            colptr[j] = g
        end
    end
end

#=
    MadCore.tril_to_full!
=#

@kernel function _tril_to_full_kernel!(dense)
    i, j = @index(Global, NTuple)
    @inbounds if i > j
        dense[j, i] = dense[i, j]
    end
end

#=
    MadCore.force_lower_triangular!
=#

@kernel function _force_lower_triangular_kernel!(I, J)
    i = @index(Global)

    @inbounds if J[i] > I[i]
        tmp = J[i]
        J[i] = I[i]
        I[i] = tmp
    end
end

#=
    MadCore.coo_to_csc
=#

# The hash table stores in each slot the index of a COO entry (0: empty), and entries with the same
# (row, column) end in the same slot. Which of them is stored depends on the order of execution;
# only its row and column are read, so nothing that is computed from the table does.

@inline function _hash_position(i, j)
    x = (UInt64(j % UInt32) << 32) | UInt64(i % UInt32)
    x = (x ⊻ (x >> 33)) * 0xff51afd7ed558ccd
    x = (x ⊻ (x >> 33)) * 0xc4ceb9fe1a85ec53
    return x ⊻ (x >> 33)
end

@kernel function _hash_insert_kernel!(table, slot, @Const(I), @Const(J))
    k = @index(Global)
    @inbounds begin
        i, j = I[k], J[k]
        mask = UInt64(length(table) - 1)
        h = Int(_hash_position(i, j) & mask) + 1
        while true
            q = table[h]
            if q == 0
                q, claimed = @atomicreplace table[h] zero(Int32) => k % Int32
                claimed && break
            end
            I[q] == i && J[q] == j && break
            h = h == length(table) ? 1 : h + 1
        end
        slot[k] = h % Int32
    end
end

@kernel function _count_columns_kernel!(colptr, @Const(table), @Const(J))
    h = @index(Global)
    @inbounds begin
        q = table[h]
        if q != 0
            @atomic colptr[J[q] + 1] += one(Int32)
        end
    end
end

@kernel function _place_rows_kernel!(rowval, next, @Const(table), @Const(I), @Const(J))
    h = @index(Global)
    @inbounds begin
        q = table[h]
        if q != 0
            p = @atomic next[J[q]] += one(Int32)
            rowval[p - 1] = I[q]
        end
    end
end

# the position in the CSC pattern of every slot of the table
@kernel function _rank_slots_kernel!(rank, @Const(table), @Const(colptr), @Const(rowval), @Const(I), @Const(J))
    h = @index(Global)
    @inbounds begin
        q = table[h]
        if q != 0
            i, j = I[q], J[q]
            lo, hi = Int(colptr[j]), Int(colptr[j + 1]) - 1
            while lo < hi
                mid = (lo + hi) >> 1
                if rowval[mid] < i
                    lo = mid + 1
                else
                    hi = mid
                end
            end
            rank[h] = lo % Int32
        end
    end
end

@kernel function _map_entries_kernel!(cscmap, groupptr, @Const(rank), @Const(slot))
    k = @index(Global)
    @inbounds begin
        r = rank[slot[k]]
        cscmap[k] = r
        @atomic groupptr[r + 1] += one(Int32)
    end
end

@kernel function _place_entries_kernel!(entries, next, @Const(cscmap))
    k = @index(Global)
    @inbounds begin
        p = @atomic next[cscmap[k]] += one(Int32)
        entries[p - 1] = k % Int32
    end
end

# insertion sort of each group; only for short groups
@kernel function _sort_short_groups_kernel!(values, @Const(ptr))
    g = @index(Global)
    @inbounds begin
        first, last = Int(ptr[g]), Int(ptr[g + 1]) - 1
        for a in (first + 1):last
            x = values[a]
            b = a - 1
            while b >= first && values[b] > x
                values[b + 1] = values[b]
                b -= 1
            end
            values[b + 1] = x
        end
    end
end

@kernel function _group_keys_kernel!(keys, @Const(values), @Const(ptr))
    g = @index(Global)
    @inbounds for a in ptr[g]:(ptr[g + 1] - 1)
        keys[a] = (UInt64(g) << 32) | UInt64(values[a])
    end
end

#=
    MadCore.count_rows
=#

@kernel function _count_rows_kernel!(counts, @Const(I))
    k = @index(Global)
    @inbounds @atomic counts[I[k]] += one(Int32)
end

#=
    MadCore.build_condensed_aug_coord!
=#

@kernel function _transfer_hessian_kernel!(y, @Const(ptr), @Const(x))
    index = @index(Global)
    @inbounds i, j = ptr[index]
    @inbounds y[i] += x[j]
end

@kernel function _transfer_jtsj_kernel!(y, @Const(ptr), @Const(ptrptr), @Const(x), @Const(s))
    index = @index(Global)
    @inbounds for index2 in ptrptr[index]:(ptrptr[index + 1] - 1)
        i, (j, k, l) = ptr[index2]
        y[i] += s[j] * x[k] * x[l]
    end
end

@kernel function _diag_operation_kernel!(
        y,
        @Const(A),
        @Const(x),
        @Const(alpha),
        @Const(idx_to),
        @Const(idx_fr)
    )
    i = @index(Global)
    @inbounds begin
        to = idx_to[i]
        fr = idx_fr[i]
        y[to] -= alpha * A[fr] * x[to]
    end
end

# Subtract the double-counted diagonal of a lower-triangular CSC after a
# symmetric product computed as L*x + Lᵀ*x. For column j the diagonal entry is
# the first stored entry (row == j) when present.
@kernel function _sub_tril_diag_kernel!(
        wx,
        @Const(colptr),
        @Const(rowval),
        @Const(nzval),
        @Const(x),
        @Const(alpha),
    )
    j = @index(Global)
    @inbounds begin
        for p in colptr[j]:(colptr[j + 1] - 1)
            if rowval[p] == j
                wx[j] -= alpha * nzval[p] * x[j]
                break
            end
        end
    end
end

#=
    MadCore.compress_hessian! / MadCore.compress_jacobian!
=#

@kernel function _transfer_to_csc_kernel!(y, @Const(ptr), @Const(ptrptr), @Const(x))
    index = @index(Global)
    @inbounds begin
        first, last = ptrptr[index], ptrptr[index + 1] - 1
        # the sum is accumulated locally: one read and one write of the slot for all its sources
        acc = zero(eltype(y))
        for index2 in first:last
            acc += x[ptr[index2][2]]
        end
        y[ptr[first][1]] += acc
    end
end

#=
    MadCore.update_con_scale_sparse!
=#

@kernel function _set_con_scale_sparse_kernel!(
        con_scale,
        @Const(ptr),
        @Const(inds),
        @Const(jac_I),
        @Const(jac_buffer)
    )
    index = @index(Global)

    @inbounds begin
        rng = ptr[index]:(ptr[index + 1] - 1)

        for k in rng
            (row, i) = inds[k]
            con_scale[row] = max(con_scale[row], abs(jac_buffer[i]))
        end
    end
end

#=
    MadCore._build_condensed_aug_symbolic_hess
=#

@kernel function _build_condensed_aug_symbolic_hess_kernel!(
        sym,
        sym2,
        @Const(colptr),
        @Const(rowval)
    )
    i = @index(Global)
    @inbounds for j in colptr[i]:(colptr[i + 1] - 1)
        c = rowval[j]
        sym[j] = (0, j, 0)
        sym2[j] = (c, i)
    end
end

#=
    MadCore._build_condensed_aug_symbolic_jt
=#

@kernel function _build_condensed_aug_symbolic_jt_kernel!(
        sym,
        sym2,
        @Const(colptr),
        @Const(rowval),
        @Const(offsets)
    )
    i = @index(Global)
    @inbounds begin
        cnt = if i == 1
            0
        else
            offsets[i - 1]
        end
        for j in colptr[i]:(colptr[i + 1] - 1)
            c1 = rowval[j]
            for k in j:(colptr[i + 1] - 1)
                c2 = rowval[k]
                cnt += 1
                sym[cnt] = (i, j, k)
                sym2[cnt] = (c2, c1)
            end
        end
    end
end

#=
    MadCore._build_condensed_aug_symbolic
=#

# the column of every nonzero
@kernel function _expand_columns_kernel!(cols, @Const(colptr))
    i = @index(Global)
    @inbounds for j in colptr[i]:(colptr[i + 1] - 1)
        cols[j] = i % Int32
    end
end

# The products of nonzero j of Jt with the nonzeros k >= j of its column: their positions (I, J) in the
# condensed matrix and their sources (column, j, k), in the order of _build_condensed_aug_symbolic_jt.
@kernel function _expand_products_kernel!(I, J, sources, @Const(cols), @Const(colptr), @Const(rowval), @Const(offsets))
    j = @index(Global)
    @inbounds begin
        i = cols[j]
        first, last = Int(colptr[i]), Int(colptr[i + 1]) - 1
        a = j - first       # nonzeros of the column before this one, with last - first + 1, ... products
        cnt = (i == 1 ? 0 : Int(offsets[i - 1])) + a * (last - first + 1) - (a * (a - 1)) ÷ 2
        for k in j:last
            cnt += 1
            I[cnt] = rowval[k]
            J[cnt] = rowval[j]
            sources[cnt] = (i, j % Int32, k % Int32)
        end
    end
end

@kernel function _gather_products_kernel!(jptr, @Const(entries), @Const(position), @Const(sources))
    q = @index(Global)
    @inbounds begin
        e = entries[q]
        i, j, k = sources[e]
        jptr[q] = (position[e], (Int(i), Int(j), Int(k)))
    end
end

#=
    MadCore._build_scale_augmented_system_coo!
=#

@kernel function _scale_augmented_system_coo_kernel!(dest_V, @Const(src_I), @Const(src_J), @Const(src_V), @Const(scaling), @Const(n), @Const(m))
    k = @index(Global, Linear)
    i = src_I[k]
    j = src_J[k]

    # Primal regularization pr_diag
    if k <= n
        dest_V[k] = src_V[k]
        # Hessian block
    elseif i <= n && j <= n
        dest_V[k] = src_V[k] * scaling[i] * scaling[j]
        # Jacobian block
    elseif n + 1 <= i <= n + m && j <= n
        dest_V[k] = src_V[k] * scaling[j]
        # Dual regularization du_diag
    elseif (n + 1 <= i <= n + m) && (n + 1 <= j <= n + m)
        dest_V[k] = src_V[k]
    end
end
