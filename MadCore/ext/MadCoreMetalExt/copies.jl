#=
    Copies that avoid host waits on Metal

    Metal.jl copies GPU to GPU with a host memcpy over unified memory, which needs a
    `synchronize()` first. MadNLP's KKT vectors are views of one parent, so every broadcast that
    unaliases its arguments copies, and each copy drained the GPU queue. A copy kernel is ordered
    on the queue like any other launch and needs no host wait.

    Small GPU to host reads (reduction results, scalars) wait for the command buffer to complete
    (about 290 µs on an M2 Pro). Instead, a one-thread kernel copies the values into a buffer in
    shared storage and then writes a tag; the host commits the open batch and polls the tag in
    unified memory (about 120 µs). The kernel is ordered after all earlier work on the queue, so
    the values are current. The poll is bounded; past it, the stock synchronizing copy is used.
=#

@kernel function _device_copy_kernel!(dest, doffs, @Const(src), soffs)
    i = @index(Global)
    @inbounds dest[doffs + i - 1] = src[soffs + i - 1]
end

function Base.unsafe_copyto!(dev::Metal.MTL.MTLDevice, dest::MtlArray{T}, doffs::Integer, src::MtlArray{T}, soffs::Integer, n::Integer) where {T}
    isbitstype(T) || return invoke(Base.unsafe_copyto!,
        Tuple{Metal.MTL.MTLDevice, MtlArray{T}, Any, MtlArray{T}, Any, Any}, dev, dest, doffs, src, soffs, n)
    n == 0 && return dest
    _device_copy_kernel!(MetalBackend(), 256)(dest, Int(doffs), src, Int(soffs); ndrange = Int(n))
    return dest
end

const _READBACK_MAX = 16
const _READBACK_POLL_NS = 2_000_000_000
const _READBACK_STATE = Dict{DataType, Any}()
const _READBACK_TAG = Ref(UInt32(0))
# polled readbacks and those that timed out (diagnostics)
const READBACK_STATS = Ref((polled = 0, timeouts = 0))

function _readback_kernel!(buf, flag, src, soffs, n, tag)
    if thread_position_in_grid_1d() == 1
        for k in 1:n
            @inbounds buf[k] = src[soffs + k - 1]
        end
        Metal.threadgroup_barrier(Metal.MemoryFlagDevice)
        @inbounds flag[1] = tag
    end
    return
end

function _readback_state(::Type{T}) where {T}
    return get!(_READBACK_STATE, T) do
        buf = MtlArray{T, 1, Metal.SharedStorage}(undef, _READBACK_MAX)
        flag = MtlArray{UInt32, 1, Metal.SharedStorage}(zeros(UInt32, 1))
        # host views of the same unified memory
        (buf = buf, flag = flag, hbuf = unsafe_wrap(Array, buf), hflag = unsafe_wrap(Array, flag))
    end
end

function Base.unsafe_copyto!(dev::Metal.MTL.MTLDevice, dest::Array{T}, doffs::Integer, src::MtlArray{T}, soffs::Integer, n::Integer) where {T}
    if 0 < n <= _READBACK_MAX && isbitstype(T)
        st = _readback_state(T)
        tag = (_READBACK_TAG[] += UInt32(1))
        @metal threads = 1 _readback_kernel!(st.buf, st.flag, src, Int(soffs), Int(n), tag)
        Metal.flush!()
        t0 = time_ns()
        pflag = pointer(st.hflag)
        polled = true
        while unsafe_load(pflag) != tag
            if time_ns() - t0 > _READBACK_POLL_NS
                READBACK_STATS[] = (polled = READBACK_STATS[].polled, timeouts = READBACK_STATS[].timeouts + 1)
                polled = false
                break
            end
            ccall(:jl_cpu_pause, Cvoid, ())
        end
        pbuf = pointer(st.hbuf)
        for k in 1:n
            @inbounds dest[doffs + k - 1] = unsafe_load(pbuf, k)
        end
        if polled
            READBACK_STATS[] = (polled = READBACK_STATS[].polled + 1, timeouts = READBACK_STATS[].timeouts)
            return dest
        end
    end
    return invoke(Base.unsafe_copyto!, Tuple{Metal.MTL.MTLDevice, Array{T}, Any, MtlArray{T}, Any, Any},
                  dev, dest, doffs, src, soffs, n)
end
