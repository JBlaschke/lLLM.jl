# Quantized weights on the GPU: docs/architecture.md, section 20.
#
# The packed codes and the scales and offsets stay as the file has them. One
# column of x (decode) is read by a kernel on the packed words; several
# columns (prefill) expand the matrix to Float16 in a scratch array and use
# the library product.

const QMat = QuantizedMatrix{<:MtlMatrix{UInt32}, <:MtlMatrix{UInt32}}

# Eight (four) codes of one word times x: the dot product with the codes
# not yet scaled.
@inline function code_dot(word::UInt32, x, base, ::Val{BITS}) where {BITS}
    mask = UInt32((1 << BITS) - 1)
    s    = 0f0
    for k in 0:(32 ÷ BITS - 1)
        c  = (word >> UInt32(BITS * k)) & mask
        s += Float32(c) * @inbounds x[base + Int32(k) + Int32(1)]
    end
    return s
end

@inline unpack_params(so::UInt32) = (
    Float32(reinterpret(Float16, UInt16(so & 0xffff))),
    Float32(reinterpret(Float16, UInt16(so >> 16)))
)

# xs[g] = sum of x over group g, divided by the words per group: the kernel
# adds the offset term once for each word.
function group_sums_kernel!(xs, x, scale, ::Val{G}) where {G}
    k = Int32(thread_position_in_grid().x)
    if k <= Int32(length(xs))
        a = 0f0
        for i in Int32(1):Int32(G)
            a += @inbounds x[(k - Int32(1)) * Int32(G) + i]
        end
        @inbounds xs[k] = a * scale
    end
    return
end

@inline simd_sums(acc::NTuple{C, Float32}) where {C} =
    ntuple(c -> simd_sum(acc[c]), Val(C))

@inline function qstep(
            acc, P, SO, x, xs, w0, j0, nw, nout,
            ::Val{BITS}, ::Val{GW}, ::Val{NW}, ::Val{C}
        ) where {BITS, GW, NW, C}
    K = Int32(32 ÷ BITS)
    return ntuple(Val(C)) do c
        col = min(j0 + Int32(c), nout)
        a   = acc[c]
        for q in Int32(0):Int32(NW - 1)
            w = w0 + q
            if w < nw
                g          = w ÷ Int32(GW)
                word       = @inbounds P[w + Int32(1), col]
                so         = @inbounds SO[g + Int32(1), col]
                xg         = @inbounds xs[g + Int32(1)]
                sc, of     = unpack_params(so)
                a         += sc * code_dot(word, x, w * K, Val(BITS)) + of * xg
            end
        end
        a
    end
end

# y[j] = sum_i W[i, j] x[i]. A simdgroup computes C outputs, each lane NW
# consecutive words a step; a threadgroup holds S simdgroups.
function qgemv_kernel!(
            y, P, SO, x, xs,
            ::Val{BITS}, ::Val{GW}, ::Val{NW}, ::Val{C}, ::Val{S}
        ) where {BITS, GW, NW, C, S}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    tg   = Int32(threadgroup_position_in_grid().x) - Int32(1)
    j0   = (tg * Int32(S) + sg) * Int32(C)
    nw   = Int32(size(P, 1))
    nout = Int32(size(P, 2))
    acc  = ntuple(_ -> 0f0, Val(C))
    w0   = lane * Int32(NW)
    while w0 < nw
        acc = qstep(
            acc, P, SO, x, xs, w0, j0, nw, nout,
            Val(BITS), Val(GW), Val(NW), Val(C)
        )
        w0 += Int32(32 * NW)
    end
    total = simd_sums(acc)
    for c in 1:C
        if lane == Int32(c - 1) && j0 + Int32(c) <= nout
            @inbounds y[j0 + Int32(c)] = total[c]
        end
    end
    return
end

# out[i, t] = W[i, tokens[t] + 1] as Float32
function qembed_kernel!(out, P, SO, tokens, ::Val{BITS}, ::Val{G}) where {BITS, G}
    idx = Int32(thread_position_in_grid().x)
    h   = Int32(size(out, 1))
    if idx <= Int32(length(out))
        i    = (idx - Int32(1)) % h
        t    = (idx - Int32(1)) ÷ h + Int32(1)
        col  = @inbounds tokens[t] + Int32(1)
        K    = Int32(32 ÷ BITS)
        word = @inbounds P[i ÷ K + Int32(1), col]
        code = (word >> UInt32(BITS * (i % K))) & UInt32((1 << BITS) - 1)
        sc, of = unpack_params(@inbounds SO[i ÷ Int32(G) + Int32(1), col])
        @inbounds out[idx] = sc * Float32(code) + of
    end
    return
end

# the whole matrix as Float16, (in, out)
function expand_kernel!(out, P, SO, ::Val{BITS}, ::Val{G}) where {BITS, G}
    idx = Int32(thread_position_in_grid().x)
    nin = Int32(size(out, 1))
    if idx <= Int32(length(out))
        i    = (idx - Int32(1)) % nin
        j    = (idx - Int32(1)) ÷ nin + Int32(1)
        K    = Int32(32 ÷ BITS)
        word = @inbounds P[i ÷ K + Int32(1), j]
        code = (word >> UInt32(BITS * (i % K))) & UInt32((1 << BITS) - 1)
        sc, of = unpack_params(@inbounds SO[i ÷ Int32(G) + Int32(1), j])
        @inbounds out[idx] = Float16(sc * Float32(code) + of)
    end
    return
end

# ---- operations ------------------------------------------------------------

words_per_group(Q::QuantizedMatrix) = Q.group * Q.bits ÷ 32

function group_sums(Q::QMat, x)
    ng = Q.in ÷ Q.group
    xs = alloc(ng)
    launch(
        group_sums_kernel!, xs, x, 1f0 / words_per_group(Q), Val(Q.group);
        threads = 128, groups = cld(ng, 128)
    )
    return xs
end

const Q_NW = 2
const Q_C  = 2
const Q_S  = 4

function qgemv!(y, Q::QMat, x, xs)
    launch(
        qgemv_kernel!, y, Q.codes, Q.params, x, xs,
        Val(Q.bits), Val(words_per_group(Q)), Val(Q_NW), Val(Q_C), Val(Q_S);
        threads = 32Q_S, groups = cld(size(Q, 2), Q_S * Q_C)
    )
    return y
end

function checkin(Q, x)
    Q.in == size(x, 1) || throw(DimensionMismatch(
        "linear: weight has $(Q.in) inputs, x has $(size(x, 1))"
    ))
    return nothing
end

function lLLM.linear(Q::QMat, x::MtlVector{Float32})
    checkin(Q, x)
    xs = group_sums(Q, x)
    y  = qgemv!(alloc(size(Q, 2)), Q, x, xs)
    Metal.unsafe_free!(xs)
    return y
end

# The Float16 scratch of the product on several columns: one array for all
# matrices, as large as the largest matrix that has been used with it. It is
# kept between calls (a pass would otherwise allocate it dozens of times)
# and counted: `scratch_bytes()`.
const SCRATCH = Ref{Union{Nothing, MtlVector{Float16, Metal.PrivateStorage}}}(
    nothing
)

scratch_bytes() = SCRATCH[] === nothing ? 0 : 2 * length(SCRATCH[])

function scratch(n)
    s = SCRATCH[]
    if s === nothing || length(s) < n
        s === nothing || Metal.unsafe_free!(s)
        SCRATCH[] = nothing
        s = MtlVector{Float16, Metal.PrivateStorage}(undef, n)
        SCRATCH[] = s
    end
    return s
end

"Free the Float16 scratch that products on several columns keep."
function release_scratch!()
    s = SCRATCH[]
    s === nothing || Metal.unsafe_free!(s)
    SCRATCH[] = nothing
    return nothing
end

function expand(Q::QMat)
    n = Q.in * size(Q, 2)
    s = scratch(n)
    W = reshape(view(s, 1:n), Q.in, size(Q, 2))
    launch(
        expand_kernel!, W, Q.codes, Q.params, Val(Q.bits), Val(Q.group);
        threads = 256, groups = cld(n, 256)
    )
    return W
end

function lLLM.linear(Q::QMat, x::MtlMatrix{Float32})
    checkin(Q, x)
    T = size(x, 2)
    if T == 1
        xs = group_sums(Q, x)
        y  = qgemv!(alloc(size(Q, 2), 1), Q, x, xs)
        Metal.unsafe_free!(xs)
        return y
    end
    y = alloc(size(Q, 2), T)
    W = expand(Q)
    mul!(y, W', x)
    return y
end

# Matrices that read the same x (q, k, v and gate, up) share the group sums.
function lLLM.linears(x::MtlMatrix{Float32}, Ws::QMat...)
    if size(x, 2) == 1 && all(W -> W.group == Ws[1].group, Ws)
        foreach(W -> checkin(W, x), Ws)
        xs = group_sums(Ws[1], x)
        ys = map(W -> qgemv!(alloc(size(W, 2), 1), W, x, xs), Ws)
        Metal.unsafe_free!(xs)
        return ys
    end
    return map(W -> lLLM.linear(W, x), Ws)
end

function lLLM.embed(Q::QMat, tokens::AbstractVector{<:Integer})
    out = alloc(Q.in, length(tokens))
    ids = MtlVector{Int32}(Int32.(tokens))
    launch(
        qembed_kernel!, out, Q.codes, Q.params, ids,
        Val(Q.bits), Val(Q.group);
        threads = 256, groups = cld(length(out), 256)
    )
    Metal.unsafe_free!(ids)
    return out
end

lLLM._cache_array(::QMat, dims...) = alloc(dims...)

# ---- loading ---------------------------------------------------------------

function _on_gpu_words(raw::Array, dims)
    ptr = Ptr{UInt32}(pointer(raw))
    UInt(ptr) % 4 == 0 && return unsafe_wrap(MtlArray, ptr, dims)
    return MtlArray(copy(reshape(reinterpret(UInt32, vec(raw)), dims)))
end

function _quantized(t)
    ng     = t.in ÷ t.group
    codes  = _on_gpu(t.codes)
    params = _on_gpu_words(t.params, (ng, size(t.codes, 2)))
    return QuantizedMatrix(codes, params, t.in, t.bits, t.group)
end

# A matrix made on the host, copied to the GPU (tests and benchmarks).
upload(q::QuantizedMatrix) = QuantizedMatrix(
    MtlArray(q.codes), MtlArray(q.params), q.in, q.bits, q.group
)
