# `refill_active!` on a GPU, without allocating, in three kernels over blocks of positions: each
# block counts its positions; one workgroup turns the counts into the number in the blocks before
# each; each block writes its positions after those. The counts stay on the device until
# `finish_refills!` reads those of every refill since the last call in one transfer.

# The masks read as one, as their concatenation
struct _ConcatMask{A, B}
    a::A
    b::B
    na::Int
end
Adapt.adapt_structure(to, m::_ConcatMask) = _ConcatMask(Adapt.adapt(to, m.a), Adapt.adapt(to, m.b), m.na)
@inline Base.getindex(m::_ConcatMask, i::Int) = i <= m.na ? m.a[i] : m.b[i - m.na]
_concat_masks(mask) = mask
_concat_masks(mask, masks...) = _ConcatMask(mask, _concat_masks(masks...), length(mask))
_mask_length(mask) = length(mask)
_mask_length(m::_ConcatMask) = m.na + _mask_length(m.b)

const _GROUP_LOG2 = 8
const _GROUP = 1 << _GROUP_LOG2
@assert _GROUP == MadCore._REFILL_BLOCK

# The inclusive scan of `v` over the workgroup, in `scan`
@inline function _group_scan!(scan, t, v)
    scan[t] = v
    @synchronize
    for step in 0:(_GROUP_LOG2 - 1)
        d = 1 << step
        u = t > d ? scan[t - d] : 0
        @synchronize
        scan[t] += u
        @synchronize
    end
    return scan[t]
end

@kernel function _count_blocks_kernel!(blocks, mask, len)
    t, g = @index(Local, Linear), @index(Group, Linear)
    scan = @localmem Int (_GROUP,)
    i = (g - 1) * _GROUP + t
    total = _group_scan!(scan, t, Int(i <= len && mask[i]))
    if t == _GROUP
        blocks[g] = total
    end
end

# The counts of the `nblocks` blocks become the numbers in the blocks before them; the total goes to
# `found[2j - 1]`, and `found[2j]` starts at zero
@kernel function _scan_blocks_kernel!(blocks, nblocks, found, j)
    t = @index(Local, Linear)
    scan = @localmem Int (_GROUP,)
    before = @localmem Int (1,)
    if t == 1
        before[1] = 0
    end
    @synchronize
    for chunk in 0:(cld(nblocks, _GROUP) - 1)
        b = chunk * _GROUP + t
        c = b <= nblocks ? blocks[b] : 0
        k = _group_scan!(scan, t, c)
        if b <= nblocks
            blocks[b] = before[1] + k - c
        end
        @synchronize
        if t == _GROUP
            before[1] += k
        end
        @synchronize
    end
    if t == 1
        found[2j - 1] = before[1]
        found[2j] = 0
    end
end

# Each block writes its positions, up to the capacity; the position `na`, the last of the first
# mask, gives the number found in it
@kernel function _write_positions_kernel!(buffer, mask, len, na, blocks, found, j)
    t, g = @index(Local, Linear), @index(Group, Linear)
    scan = @localmem Int (_GROUP,)
    i = (g - 1) * _GROUP + t
    hit = i <= len && mask[i]
    k = blocks[g] + _group_scan!(scan, t, Int(hit))
    if hit && k <= length(buffer)
        buffer[k] = i
    end
    if i == na
        found[2j] = k
    end
end

function MadCore.refill_active!(
        r::MadCore.ActiveRefills{<:AbstractGPUVector{Int}}, ind::MadCore.ActiveVector{Int, <:AbstractGPUVector{Int}}, masks...;
        split = nothing,
    )
    j = (r.pending[] += 1)
    j <= MadCore._MAX_REFILLS || throw(ArgumentError("refill_active!: more than $(MadCore._MAX_REFILLS) refills before `finish_refills!`"))
    buffer, mask = parent(ind), _concat_masks(masks...)
    len, nblocks = _mask_length(mask), cld(_mask_length(mask), _GROUP)
    nblocks <= length(r.blocks) || throw(ArgumentError("refill_active!: masks longer than the refills were made for"))
    backend = get_backend(buffer)
    nblocks > 0 && _count_blocks_kernel!(backend, _GROUP)(r.blocks, mask, len; ndrange = nblocks * _GROUP)
    _scan_blocks_kernel!(backend, _GROUP)(r.blocks, nblocks, r.found, j; ndrange = _GROUP)
    nblocks > 0 && _write_positions_kernel!(backend, _GROUP)(buffer, mask, len, length(first(masks)), r.blocks, r.found, j; ndrange = nblocks * _GROUP)
    r.counts[j], r.capacities[j] = MadCore.active_count(ind), length(buffer)
    r.splits[j] = split === nothing ? r.nowhere : split
    return ind
end

function MadCore.finish_refills!(r::MadCore.ActiveRefills{<:AbstractGPUVector{Int}})
    n = r.pending[]
    n == 0 && return
    r.pending[] = 0
    copyto!(r.host, 1, r.found, 1, 2n)
    for j in 1:n
        r.host[2j - 1] <= r.capacities[j] || throw(ArgumentError("refill_active!: more positions than the capacity $(r.capacities[j])"))
    end
    for j in 1:n
        r.counts[j][] = r.host[2j - 1]
        r.splits[j][] = r.host[2j]
    end
    return
end

# A single refill, as at construction
function MadCore.refill_active!(ind::MadCore.ActiveVector{Int, <:AbstractGPUVector{Int}}, masks...; split = nothing)
    r = MadCore.ActiveRefills(parent(ind), sum(length, masks))
    MadCore.refill_active!(r, ind, masks...; split)
    MadCore.finish_refills!(r)
    return ind
end
