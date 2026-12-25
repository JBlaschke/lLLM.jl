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
        # two keys at a time: two independent chains and one rescale
        i1 = i + KS
        s0 = simd_sum(kdot(qv, k, lane, g, i, hd, Int32(1)))
        s1 = simd_sum(kdot(qv, k, lane, g, min(i1, hi), hd, Int32(1)))
        s1 = i1 <= hi ? s1 : -Inf32
        mnew = max(m, max(s0, s1))
        corr = exp(m - mnew)
        p0   = exp(s0 - mnew)
        p1   = exp(s1 - mnew)
        l    = l * corr + (p0 + p1)
        acc  = vstep(acc, v, lane, g, i, hd, Int32(1), corr, p0)
        acc  = vstep(acc, v, lane, g, min(i1, hi), hd, Int32(1), 1f0, p1)
        m    = mnew
        i    = i1 + KS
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
            out, q, k, v, n, group, scale, qoff, ::Val{ER}, ::Val{HD}
        ) where {ER, HD}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    j    = Int32(threadgroup_position_in_grid().x)
    t    = qoff + (Int32(threadgroup_position_in_grid().y) - Int32(1)) *
        Int32(4) + sg + Int32(1)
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


# --- Prefill attention with 8x8 matrix products (simdgroup_matrix) ---

const Frag = NTuple{64, VecElement{Float32}}

@inline tmax(::Tuple{}) = -Inf32
@inline tmax(t::Tuple) = max(t[1], tmax(Base.tail(t)))
@inline tsum(::Tuple{}) = 0f0
@inline tsum(t::Tuple) = t[1] + tsum(Base.tail(t))

# S tile (8 queries x 8 keys) = sum over the head dimension of Q * K^T; `qf`
# holds the query fragments, `row` is the first row of this key-value head in
# the 2-D key array, `col` the first key.
@inline qk_tile(::Tuple{}, k, row, col, acc) = acc
@inline function qk_tile(qf::Tuple, k, row, col, acc)
    kf = simdgroup_load(k, (row, col))
    acc = simdgroup_multiply_accumulate(qf[1], kf, acc)
    return qk_tile(Base.tail(qf), k, row + 8, col, acc)
end

@inline put_row!(ss, r, col, ::Tuple{}) = nothing
@inline function put_row!(ss, r, col, p::Tuple)
    @inbounds ss[r + Int32(1), col] = p[1]
    return put_row!(ss, r, col + Int32(1), Base.tail(p))
end

@inline stash_frags!(os, ::Tuple{}, col, row) = nothing
@inline function stash_frags!(os, O::Tuple, col, row)
    simdgroup_store(O[1], os, (Int64(1), Int64(col)))
    return stash_frags!(os, Base.tail(O), col + 8, row)
end

# O[i] += P * V[:, i-th block of components]; `row` and `col` locate the
# transposed 8 x 8 block of the 2-D value array
@inline pv_tile(::Tuple{}, P, v, row, col) = ()
@inline function pv_tile(O::Tuple, P, v, row, col)
    vf = simdgroup_load(v, (row, col), Val(false))
    o  = simdgroup_multiply_accumulate(P, vf, O[1])
    return (o, pv_tile(Base.tail(O), P, v, row + 8, col)...)
end

@inline rescale(::Tuple{}, D) = ()
@inline rescale(O::Tuple, D) =
    (simdgroup_multiply(D, O[1]), rescale(Base.tail(O), D)...)

# One step of the online softmax for 8 queries and `8NT` keys from `kb + 1`:
# the scores by matrix products, the weights by the lanes (a lane takes one
# query and `2NT` of the keys), the sum with the values again by matrix
# products. `dg` holds the correction of the sums so far as a diagonal
# matrix: a row scale of the fragments `O`.
@inline function mma_step(
            O, m, l, qf, k, v, ss, dg, row0, kb, sg, lane, scale,
            ::Val{NT}
        ) where {NT}
    r    = lane % Int32(8)
    qt   = lane ÷ Int32(8)
    base = Int32(32) * sg
    simdgroup_barrier(Metal.MemoryFlagThreadGroup)
    for tj in Int32(0):Int32(NT - 1)
        S = qk_tile(
            qf, k, row0, Int64(kb + 8 * tj + 1),
            Metal.simdgroup_matrix_init_filled(0f0)
        )
        simdgroup_store(S, ss, (Int64(1), Int64(base + 8 * tj + 1)))
    end
    simdgroup_barrier(Metal.MemoryFlagThreadGroup)
    c0   = qt * Int32(2NT)
    sv   = ntuple(
        e -> @inbounds(ss[r + Int32(1), base + c0 + Int32(e)]) * scale,
        Val(2NT)
    )
    rmax = tmax(sv)
    rmax = max(rmax, simd_shuffle_xor(rmax, 0x08))
    rmax = max(rmax, simd_shuffle_xor(rmax, 0x10))
    mnew = max(m, rmax)
    corr = exp(m - mnew)
    pv   = map(s -> exp(s - mnew), sv)
    put_row!(ss, r, base + c0 + Int32(1), pv)
    psum = tsum(pv)
    psum += simd_shuffle_xor(psum, 0x08)
    psum += simd_shuffle_xor(psum, 0x10)
    l    = l * corr + psum
    if qt == Int32(0)
        @inbounds dg[r + Int32(1), Int32(8) * sg + r + Int32(1)] = corr
    end
    simdgroup_barrier(Metal.MemoryFlagThreadGroup)
    D = simdgroup_load(dg, (Int64(1), Int64(8 * sg + 1)))
    O = rescale(O, D)
    for tj in Int32(0):Int32(NT - 1)
        P = simdgroup_load(ss, (Int64(1), Int64(base + 8 * tj + 1)))
        O = pv_tile(O, P, v, row0, Int64(kb + 8 * tj + 1))
    end
    return O, mnew, l
end

@inline kdot2(::Tuple{}, k, lane, row, i, hd, e) = 0f0
@inline function kdot2(qv::Tuple, k, lane, row, i, hd, e)
    c = component(lane, e)
    x = c <= hd ? qv[1] * @inbounds(k[row + c, i]) : 0f0
    return x + kdot2(Base.tail(qv), k, lane, row, i, hd, e + 1)
end

@inline vstep2(::Tuple{}, v, lane, row, i, hd, e, corr, p) = ()
@inline function vstep2(acc::Tuple, v, lane, row, i, hd, e, corr, p)
    c  = component(lane, e)
    vv = c <= hd ? @inbounds(v[row + c, i]) : 0f0
    return (
        acc[1] * corr + p * vv,
        vstep2(Base.tail(acc), v, lane, row, i, hd, e + 1, corr, p)...
    )
end

@inline function load_o(os, qi, off, lane, hd, ::Val{ER}) where {ER}
    return ntuple(Val(ER)) do e
        c = component(lane, e)
        c <= hd ? @inbounds(os[qi, off + c]) : 0f0
    end
end

@inline function write_o!(out, acc::Tuple, l, lane, row, t, hd, e)
    c = component(lane, e)
    if c <= hd
        @inbounds out[row + c, t] = acc[1] / l
    end
    return write_o!(out, Base.tail(acc), l, lane, row, t, hd, e + 1)
end
@inline write_o!(out, ::Tuple{}, l, lane, row, t, hd, e) = nothing

# Prefill attention for blocks of 8 queries of one head (a simdgroup each; a
# threadgroup has 4). The arrays are the 2-D reshapes (hd * heads, T) of q and
# out and (hd * kv_heads, capacity) of k and v. The keys that all 8 queries
# see are done by `mma_step`; the few after them (at most 15, where the
# causal mask cuts) one query at a time with the scalar online softmax,
# continuing from the state of the first part. Queries are 8 * (T ÷ 8) or
# fewer; the rest is for `attention_block_kernel!`.
function attention_mma_kernel!(
            out, q, k, v, n, group, scale, ::Val{NF}
        ) where {NF}
    HD   = Int32(8NF)
    ER   = cld(8NF, 32)
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    j    = Int32(threadgroup_position_in_grid().x)
    blk  = (Int32(threadgroup_position_in_grid().y) - Int32(1)) * Int32(4) + sg
    T    = Int32(size(q, 2))
    g    = (j - Int32(1)) ÷ group + Int32(1)
    r    = lane % Int32(8)
    qt   = lane ÷ Int32(8)

    ss = MtlThreadGroupArray(Float32, (8, 128))
    dg = MtlThreadGroupArray(Float32, (8, 32))
    os = MtlThreadGroupArray(Float32, (8, 32NF))
    ms = MtlThreadGroupArray(Float32, 32)
    ls = MtlThreadGroupArray(Float32, 32)
    for e in lane:Int32(32):Int32(63)
        @inbounds dg[e % Int32(8) + Int32(1), Int32(8) * sg + e ÷ Int32(8) +
            Int32(1)] = 0f0
    end
    simdgroup_barrier(Metal.MemoryFlagThreadGroup)

    if blk < T ÷ Int32(8)
        t0    = blk * Int32(8)
        kfull = ((n - T + t0 + Int32(1)) ÷ Int32(8)) * Int32(8)
        row0  = Int64(HD * (g - Int32(1)) + Int32(1))
        qf    = ntuple(Val(NF)) do ci
            simdgroup_load(
                q, (Int64(HD * (j - Int32(1)) + Int32(8 * (ci - 1)) + Int32(1)),
                    Int64(t0 + Int32(1))), Val(false)
            )
        end
        O  = ntuple(_ -> Metal.simdgroup_matrix_init_filled(0f0), Val(NF))
        m  = -Inf32
        l  = 0f0
        kb = Int32(0)
        while kb + Int32(32) <= kfull
            O, m, l = mma_step(
                O, m, l, qf, k, v, ss, dg, row0, kb, sg, lane, scale, Val(4)
            )
            kb += Int32(32)
        end
        while kb + Int32(8) <= kfull
            O, m, l = mma_step(
                O, m, l, qf, k, v, ss, dg, row0, kb, sg, lane, scale, Val(1)
            )
            kb += Int32(8)
        end
        stash_frags!(os, O, HD * sg + Int32(1), Int32(1))
        if qt == Int32(0)
            @inbounds ms[Int32(8) * sg + r + Int32(1)] = m
            @inbounds ls[Int32(8) * sg + r + Int32(1)] = l
        end
        simdgroup_barrier(Metal.MemoryFlagThreadGroup)

        orow = Int32(HD * (j - Int32(1)))
        for qi in Int32(0):Int32(7)
            t   = t0 + qi + Int32(1)
            vis = n - T + t
            qv  = ntuple(Val(ER)) do e
                c = component(lane, e)
                c <= HD ? @inbounds(q[orow + c, t]) * scale : 0f0
            end
            mq  = @inbounds ms[Int32(8) * sg + qi + Int32(1)]
            lq  = @inbounds ls[Int32(8) * sg + qi + Int32(1)]
            acc = load_o(os, qi + Int32(1), HD * sg, lane, HD, Val(ER))
            i   = kfull + Int32(1)
            krow = Int32(HD * (g - Int32(1)))
            while i <= vis
                s    = simd_sum(kdot2(qv, k, lane, krow, i, HD, Int32(1)))
                mnew = max(mq, s)
                corr = exp(mq - mnew)
                p    = exp(s - mnew)
                lq   = lq * corr + p
                acc  = vstep2(acc, v, lane, krow, i, HD, Int32(1), corr, p)
                mq   = mnew
                i   += Int32(1)
            end
            write_o!(out, acc, lq, lane, orow, t, HD, Int32(1))
        end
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
