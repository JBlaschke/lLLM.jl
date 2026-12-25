# Device code: the kernels. Everything is computed in Float32; weights are
# read as 32-bit words holding two 16-bit values (bfloat16 or Float16).

@inline function simd_sum(v::Float32)
    v += simd_shuffle_xor(v, 0x10)
    v += simd_shuffle_xor(v, 0x08)
    v += simd_shuffle_xor(v, 0x04)
    v += simd_shuffle_xor(v, 0x02)
    v += simd_shuffle_xor(v, 0x01)
    return v
end

@inline lo_weight(word::UInt32, ::Val{:bf16}) = reinterpret(Float32, word << 16)
@inline hi_weight(word::UInt32, ::Val{:bf16}) =
    reinterpret(Float32, word & 0xffff0000)
@inline lo_weight(word::UInt32, ::Val{:f16}) =
    Float32(reinterpret(Float16, UInt16(word & 0xffff)))
@inline hi_weight(word::UInt32, ::Val{:f16}) =
    Float32(reinterpret(Float16, UInt16(word >> 16)))

@inline half_weight(h::UInt16, ::Val{:bf16}) =
    reinterpret(Float32, UInt32(h) << 16)
@inline half_weight(h::UInt16, ::Val{:f16}) =
    Float32(reinterpret(Float16, h))

# y[j] = sum_i W[i, j] x[i] for one vector x. W is (in / 2, out) words; a
# simdgroup computes one output, each lane NW consecutive words per step.
function gemv_kernel!(y, W, x, ::Val{F}, ::Val{NW}) where {F, NW}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    tg   = Int32(threadgroup_position_in_grid().x) - Int32(1)
    j    = tg * Int32(4) + sg + Int32(1)
    nw   = Int32(size(W, 1))
    acc  = 0f0
    if j <= Int32(size(W, 2))
        w0 = lane * Int32(NW)
        while w0 < nw
            for q in Int32(0):Int32(NW - 1)
                w = w0 + q
                if w < nw
                    word  = @inbounds W[w + Int32(1), j]
                    acc  += lo_weight(word, Val(F)) *
                        @inbounds x[2 * w + Int32(1)]
                    acc  += hi_weight(word, Val(F)) *
                        @inbounds x[2 * w + Int32(2)]
                end
            end
            w0 += Int32(32 * NW)
        end
    end
    acc = simd_sum(acc)
    if lane == Int32(0) && j <= Int32(size(W, 2))
        @inbounds y[j] = acc
    end
    return
end

# out[:, t] = E[:, tokens[t] + 1] as Float32; E is (hidden, vocab) UInt16
function embed_kernel!(out, E, tokens, ::Val{F}) where {F}
    idx = Int32(thread_position_in_grid().x)
    h   = Int32(size(out, 1))
    if idx <= Int32(length(out))
        i = (idx - Int32(1)) % h + Int32(1)
        t = (idx - Int32(1)) ÷ h + Int32(1)
        tok = @inbounds tokens[t]
        @inbounds out[idx] = half_weight(E[i, tok + Int32(1)], Val(F))
    end
    return
end

# out = x .* w ./ sqrt(mean(x .^ 2) + eps) along the first dimension, one
# threadgroup of S simdgroups per column
function rmsnorm_kernel!(out, x, w, eps, ::Val{S}) where {S}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    col  = Int32(threadgroup_position_in_grid().x)
    rows = Int32(size(x, 1))
    tid  = sg * Int32(32) + lane
    acc  = 0f0
    i    = tid + Int32(1)
    while i <= rows
        v    = @inbounds x[i, col]
        acc += v * v
        i   += Int32(32 * S)
    end
    acc = simd_sum(acc)
    if S > 1
        part = MtlThreadGroupArray(Float32, S)
        if lane == Int32(0)
            @inbounds part[sg + Int32(1)] = acc
        end
        threadgroup_barrier(Metal.MemoryFlagThreadGroup)
        acc = 0f0
        for s in Int32(1):Int32(S)
            acc += @inbounds part[s]
        end
    end
    scale = sqrt(acc / Float32(rows) + eps)
    i     = tid + Int32(1)
    while i <= rows
        @inbounds out[i, col] = x[i, col] * w[i] / scale
        i += Int32(32 * S)
    end
    return
end

# rotate x (head_dim, heads, T) in place; thread per (i, head, t)
function rope_kernel!(x, cs, sn, p0)
    idx   = Int32(thread_position_in_grid().x)
    h     = Int32(size(x, 1) ÷ 2)
    heads = Int32(size(x, 2))
    n     = h * heads * Int32(size(x, 3))
    if idx <= n
        i = (idx - Int32(1)) % h + Int32(1)
        r = (idx - Int32(1)) ÷ h
        j = r % heads + Int32(1)
        t = r ÷ heads + Int32(1)
        c = @inbounds cs[i, p0 + t]
        s = @inbounds sn[i, p0 + t]
        a = @inbounds x[i, j, t]
        b = @inbounds x[i + h, j, t]
        @inbounds x[i, j, t]     = a * c - b * s
        @inbounds x[i + h, j, t] = b * c + a * s
    end
    return
end

# component e of the head vector that a lane holds, 1-based
@inline component(lane, e) = lane + Int32(32) * Int32(e - 1) + Int32(1)

# The per-lane tuples are walked by recursion with every value passed as an
# argument: a closure over a variable that changes becomes a boxed object,
# which the GPU compiler rejects.
@inline kdot(::Tuple{}, k, lane, g, i, hd, e) = 0f0
@inline function kdot(qv::Tuple, k, lane, g, i, hd, e)
    c = component(lane, e)
    x = c <= hd ? qv[1] * @inbounds(k[c, g, i]) : 0f0
    return x + kdot(Base.tail(qv), k, lane, g, i, hd, e + 1)
end

@inline vstep(::Tuple{}, v, lane, g, i, hd, e, corr, p) = ()
@inline function vstep(acc::Tuple, v, lane, g, i, hd, e, corr, p)
    c  = component(lane, e)
    vv = c <= hd ? @inbounds(v[c, g, i]) : 0f0
    return (
        acc[1] * corr + p * vv,
        vstep(Base.tail(acc), v, lane, g, i, hd, e + 1, corr, p)...
    )
end

@inline function stash!(acs, acc::Tuple, sg, lane, e)
    @inbounds acs[sg + Int32(1), component(lane, e)] = acc[1]
    return stash!(acs, Base.tail(acc), sg, lane, e + 1)
end
@inline stash!(acs, ::Tuple{}, sg, lane, e) = nothing

@inline function combine!(
            out, acs, ms, den, mx, ::Val{S}, j, t, hd, lane, e, ::Val{ER}
        ) where {S, ER}
    if e <= ER
        c   = component(lane, e)
        tot = 0f0
        for s in Int32(1):Int32(S)
            tot += exp(@inbounds(ms[s]) - mx) * @inbounds acs[s, c]
        end
        if c <= hd
            @inbounds out[c, j, t] = tot / den
        end
        combine!(out, acs, ms, den, mx, Val(S), j, t, hd, lane, e + 1, Val(ER))
    end
    return
end

# `HD`, the head dimension, is a type parameter in the three attention
# kernels: with a run-time value the guards of `kdot` and `vstep` made the
# loops four times slower.
# Causal attention of one query (head j, position t) per threadgroup of S
# simdgroups. Each simdgroup walks its share of the visible keys with an
# online softmax (a lane holds ER of the head_dim components), and the
# partial results are combined through threadgroup memory. No score array.
function attention_kernel!(
            out, q, k, v, n, group, scale, ::Val{S}, ::Val{ER}, ::Val{HD}
        ) where {S, ER, HD}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    j    = Int32(threadgroup_position_in_grid().x)
    t    = Int32(threadgroup_position_in_grid().y)
    hd   = Int32(HD)
    T    = Int32(size(q, 3))
    g    = (j - Int32(1)) ÷ group + Int32(1)
    vis  = n - T + t

    qv = ntuple(Val(ER)) do e
        c = component(lane, e)
        c <= hd ? @inbounds(q[c, j, t]) * scale : 0f0
    end
    m   = -Inf32
    l   = 0f0
    acc = ntuple(_ -> 0f0, Val(ER))
    i   = sg + Int32(1)
    while i <= vis
        s    = simd_sum(kdot(qv, k, lane, g, i, hd, Int32(1)))
        mnew = max(m, s)
        corr = exp(m - mnew)
        p    = exp(s - mnew)
        l    = l * corr + p
        acc  = vstep(acc, v, lane, g, i, hd, Int32(1), corr, p)
        m    = mnew
        i   += Int32(S)
    end

    ms  = MtlThreadGroupArray(Float32, S)
    ls  = MtlThreadGroupArray(Float32, S)
    acs = MtlThreadGroupArray(Float32, (S, 32 * ER))
    if lane == Int32(0)
        @inbounds ms[sg + Int32(1)] = m
        @inbounds ls[sg + Int32(1)] = l
    end
    stash!(acs, acc, sg, lane, Int32(1))
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    if sg == Int32(0)
        mx = -Inf32
        for s in Int32(1):Int32(S)
            mx = max(mx, @inbounds ms[s])
        end
        den = 0f0
        for s in Int32(1):Int32(S)
            den += exp(@inbounds(ms[s]) - mx) * @inbounds ls[s]
        end
        combine!(
            out, acs, ms, den, mx, Val(S), j, t, hd, lane, Int32(1), Val(ER)
        )
    end
    return
end

@inline function split_combine!(
            ws, acs, ms, den, mx, hh, ::Val{GS}, ::Val{S}, j, sp, hd, lane,
            e, ::Val{ER}
        ) where {GS, S, ER}
    if e <= ER
        c   = component(lane, e)
        tot = 0f0
        for s in hh + Int32(1):Int32(GS):Int32(S)
            tot += exp(@inbounds(ms[s]) - mx) * @inbounds acs[s, c]
        end
        if c <= hd
            @inbounds ws[c, j, sp] = tot
        end
        split_combine!(
            ws, acs, ms, den, mx, hh, Val(GS), Val(S), j, sp, hd, lane,
            e + 1, Val(ER)
        )
    end
    return
end

# Attention of one query (decode), with the keys cut into pieces. A
# threadgroup of S simdgroups takes one key-value head and one piece: the
# `GS` query heads that share the key-value head read its keys together (a
# simdgroup per head and key stream), so that the keys are read from memory
# once for the group. A long context then keeps the whole GPU busy. The
# piece's result is not divided by the softmax denominator: `ws[:, j, piece]`
# holds the weighted sum of the values, and `ws[hd + 1]` and `ws[hd + 2]`
# the largest score and the denominator, for `attention_merge_kernel!`.
function attention_split_kernel!(
            ws, q, k, v, n, scale, ::Val{GS}, ::Val{S}, ::Val{ER}, ::Val{HD}
        ) where {GS, S, ER, HD}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    g    = Int32(threadgroup_position_in_grid().x)
    sp   = Int32(threadgroup_position_in_grid().y)
    pieces = Int32(size(ws, 3))
    hd   = Int32(HD)
    hh   = sg % Int32(GS)
    ks   = sg ÷ Int32(GS)
    j    = (g - Int32(1)) * Int32(GS) + hh + Int32(1)
    KS   = Int32(S ÷ GS)
    len  = (n + pieces - Int32(1)) ÷ pieces
    lo   = (sp - Int32(1)) * len
    hi   = min(lo + len, n)

    qv = ntuple(Val(ER)) do e
        c = component(lane, e)
        c <= hd ? @inbounds(q[c, j, Int32(1)]) * scale : 0f0
    end
    m   = -Inf32
    l   = 0f0
    acc = ntuple(_ -> 0f0, Val(ER))
    i   = lo + ks + Int32(1)
    while i <= hi
        s    = simd_sum(kdot(qv, k, lane, g, i, hd, Int32(1)))
        mnew = max(m, s)
        corr = exp(m - mnew)
        p    = exp(s - mnew)
        l    = l * corr + p
        acc  = vstep(acc, v, lane, g, i, hd, Int32(1), corr, p)
        m    = mnew
        i   += KS
    end

    ms  = MtlThreadGroupArray(Float32, S)
    ls  = MtlThreadGroupArray(Float32, S)
    acs = MtlThreadGroupArray(Float32, (S, 32 * ER))
    if lane == Int32(0)
        @inbounds ms[sg + Int32(1)] = m
        @inbounds ls[sg + Int32(1)] = l
    end
    stash!(acs, acc, sg, lane, Int32(1))
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)
    if sg < Int32(GS)
        # the simdgroups of head `sg` are sg, sg + GS, ...
        mx = -Inf32
        for s in sg + Int32(1):Int32(GS):Int32(S)
            mx = max(mx, @inbounds ms[s])
        end
        den = 0f0
        for s in sg + Int32(1):Int32(GS):Int32(S)
            den += exp(@inbounds(ms[s]) - mx) * @inbounds ls[s]
        end
        split_combine!(
            ws, acs, ms, den, mx, sg, Val(GS), Val(S), j, sp, hd, lane,
            Int32(1), Val(ER)
        )
        if lane == Int32(0)
            @inbounds ws[hd + Int32(1), j, sp] = mx
            @inbounds ws[hd + Int32(2), j, sp] = den
        end
    end
    return
end

# out[:, j] from the pieces of `attention_split_kernel!`; thread per
# component, threadgroup per head.
function attention_merge_kernel!(out, ws)
    c      = Int32(thread_position_in_threadgroup().x)
    j      = Int32(threadgroup_position_in_grid().x)
    hd     = Int32(size(out, 1))
    pieces = Int32(size(ws, 3))
    mx     = -Inf32
    for sp in Int32(1):pieces
        mx = max(mx, @inbounds ws[hd + Int32(1), j, sp])
    end
    den = 0f0
    tot = 0f0
    for sp in Int32(1):pieces
        w    = exp(@inbounds(ws[hd + Int32(1), j, sp]) - mx)
        den += w * @inbounds ws[hd + Int32(2), j, sp]
        if c <= hd
            tot += w * @inbounds ws[c, j, sp]
        end
    end
    if c <= hd
        @inbounds out[c, j, Int32(1)] = tot / den
    end
    return
end

@inline function simd_max(v::Float32)
    v = max(v, simd_shuffle_xor(v, 0x10))
    v = max(v, simd_shuffle_xor(v, 0x08))
    v = max(v, simd_shuffle_xor(v, 0x04))
    v = max(v, simd_shuffle_xor(v, 0x02))
    v = max(v, simd_shuffle_xor(v, 0x01))
    return v
end

@inline tscale(::Tuple{}, c) = ()
@inline tscale(acc::Tuple, c) = (acc[1] * c, tscale(Base.tail(acc), c)...)

@inline function tdone!(out, acc::Tuple, l, lane, j, t, hd, e)
    c = component(lane, e)
    if c <= hd
        @inbounds out[c, j, t] = acc[1] / l
    end
    return tdone!(out, Base.tail(acc), l, lane, j, t, hd, e + 1)
end
@inline tdone!(out, ::Tuple{}, l, lane, j, t, hd, e) = nothing

# Attention for several queries (prefill): the same online softmax, but a
# simdgroup takes the keys 32 at a time. Lane `i` of the simdgroup scores key
# `i0 + i` against the query (held in threadgroup memory), the 32 weights
# are shared by shuffles, and each lane adds up the values of its own
# components. A threadgroup is 4 simdgroups: 4 consecutive queries of one
# head. No score array.
function attention_block_kernel!(
            out, q, k, v, n, group, scale, ::Val{ER}, ::Val{HD}
        ) where {ER, HD}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    j    = Int32(threadgroup_position_in_grid().x)
    t    = (Int32(threadgroup_position_in_grid().y) - Int32(1)) * Int32(4) +
        sg + Int32(1)
    hd   = Int32(HD)
    T    = Int32(size(q, 3))
    g    = (j - Int32(1)) ÷ group + Int32(1)
    vis  = t <= T ? n - T + t : Int32(0)

    qs = MtlThreadGroupArray(Float32, (128, 4))
    c  = lane
    while c < hd
        if t <= T
            @inbounds qs[c + Int32(1), sg + Int32(1)] =
                q[c + Int32(1), j, t] * scale
        end
        c += Int32(32)
    end
    threadgroup_barrier(Metal.MemoryFlagThreadGroup)

    m   = -Inf32
    l   = 0f0
    acc = ntuple(_ -> 0f0, Val(ER))
    i0  = Int32(0)
    while i0 < vis
        key = i0 + lane + Int32(1)
        kk  = min(key, vis)
        s   = 0f0
        for c in Int32(1):hd
            s += @inbounds(qs[c, sg + Int32(1)]) * @inbounds(k[c, g, kk])
        end
        s    = key <= vis ? s : -Inf32
        mnew = max(m, simd_max(s))
        corr = exp(m - mnew)
        p    = exp(s - mnew)
        l    = l * corr + simd_sum(p)
        acc  = tscale(acc, corr)
        for jj in Int32(1):Int32(32)
            if i0 + jj <= vis
                pj  = simd_shuffle(p, jj)
                acc = vstep(acc, v, lane, g, i0 + jj, hd, Int32(1), 1f0, pj)
            end
        end
        m   = mnew
        i0 += Int32(32)
    end
    if t <= T
        tdone!(out, acc, l, lane, j, t, hd, Int32(1))
    end
    return
end

function swiglu_kernel!(out, gate, up)
    i = Int32(thread_position_in_grid().x)
    if i <= Int32(length(out))
        g = @inbounds gate[i]
        @inbounds out[i] = g / (1f0 + exp(-g)) * up[i]
    end
    return
end

function add_kernel!(out, a, b)
    i = Int32(thread_position_in_grid().x)
    if i <= Int32(length(out))
        @inbounds out[i] = a[i] + b[i]
    end
    return
end

# dst[:, :, p0 + 1:p0 + T] = src
function store_kernel!(dst, src, p0)
    i = Int32(thread_position_in_grid().x)
    if i <= Int32(length(src))
        per = Int32(size(src, 1) * size(src, 2))
        t   = (i - Int32(1)) ÷ per
        r   = (i - Int32(1)) % per
        @inbounds dst[r + (p0 + t) * per + Int32(1)] = src[i]
    end
    return
end
