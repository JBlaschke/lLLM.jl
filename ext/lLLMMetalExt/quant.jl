# Quantized weights on the GPU: docs/architecture.md, section 20.
#
# The packed codes and the scales and offsets stay as the file has them. One
# column of x (decode) is read by a kernel on the packed words; several
# columns (prefill) expand the matrix to Float16 in a scratch array and use
# the library product.

const QMat = QuantizedMatrix{<:MtlMatrix{UInt32}, <:MtlMatrix{UInt32}}

# The codes of a column are a stream of bits (the layout of section 20). A
# unit is `lcm(bits, 32)` bits: 1 word of 8 codes (4 bits), 5 words of 32
# codes (5 bits), 3 words of 16 codes (6 bits), 1 word of 4 codes (8 bits).
# Inside a unit every code is at a fixed place, so a code that crosses two
# words is two shifts and an `or` with constants, and the loops unroll.
unit_words(bits) = bits == 5 ? 5 : bits == 6 ? 3 : 1
unit_codes(bits) = 32 * unit_words(bits) ÷ bits

# The dot product of the codes of a unit, not yet scaled, with x[base + 1:
# base + UC].
@inline function unit_dot(
            ws::NTuple{UW, UInt32}, x, base, ::Val{BITS}
        ) where {UW, BITS}
    UC    = 32 * UW ÷ BITS
    mask  = UInt32((1 << BITS) - 1)
    terms = ntuple(Val(UC)) do k
        p  = BITS * (k - 1)
        wi = p ÷ 32 + 1
        sh = p % 32
        c  = @inbounds ws[wi] >> UInt32(sh)
        if sh + BITS > 32
            c |= @inbounds ws[wi + 1] << UInt32(32 - sh)
        end
        Float32(c & mask) * @inbounds x[base + Int32(k)]
    end
    return reduce(+, terms)
end

# code i (0-based) of column j
@inline function code_at(P, i, j, ::Val{BITS}) where {BITS}
    p    = Int32(BITS) * i
    wi   = p ÷ Int32(32) + Int32(1)
    sh   = p % Int32(32)
    code = @inbounds P[wi, j] >> UInt32(sh)
    if sh + Int32(BITS) > Int32(32)
        code |= @inbounds P[wi + Int32(1), j] << UInt32(32 - sh)
    end
    return code & UInt32((1 << BITS) - 1)
end

@inline unpack_params(so::UInt32) = (
    Float32(reinterpret(Float16, UInt16(so & 0xffff))),
    Float32(reinterpret(Float16, UInt16(so >> 16)))
)

# xs[g] = sum of x over group g, divided by the units in a group: the kernel
# adds the offset term once for each unit.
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
            acc, P, SO, x, xs, u0, j0, nu, nout,
            ::Val{BITS}, ::Val{UW}, ::Val{UPG}, ::Val{NU}, ::Val{C}, ::Val{CHK}
        ) where {BITS, UW, UPG, NU, C, CHK}
    UC = 32 * UW ÷ BITS
    return ntuple(Val(C)) do c
        col = min(j0 + Int32(c), nout)
        a   = acc[c]
        for q in Int32(0):Int32(NU - 1)
            u = u0 + q
            if !CHK || u < nu
                ws = ntuple(
                    i -> @inbounds(P[u * Int32(UW) + Int32(i), col]), Val(UW)
                )
                g      = u ÷ Int32(UPG)
                so     = @inbounds SO[g + Int32(1), col]
                xg     = @inbounds xs[g + Int32(1)]
                sc, of = unpack_params(so)
                a     += sc * unit_dot(ws, x, u * Int32(UC), Val(BITS)) +
                    of * xg
            end
        end
        a
    end
end

# y[j] = sum_i W[i, j] x[i]. A simdgroup computes C outputs, each lane NU
# consecutive units a step; a threadgroup holds S simdgroups.
function qgemv_kernel!(
            y, P, SO, x, xs, ::Val{BITS}, ::Val{UW}, ::Val{UPG},
            ::Val{NU}, ::Val{C}, ::Val{S}
        ) where {BITS, UW, UPG, NU, C, S}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    tg   = Int32(threadgroup_position_in_grid().x) - Int32(1)
    j0   = (tg * Int32(S) + sg) * Int32(C)
    nu   = Int32(size(P, 1)) ÷ Int32(UW)
    nout = Int32(size(P, 2))
    acc  = ntuple(_ -> 0f0, Val(C))
    u0   = lane * Int32(NU)
    # full steps without the bounds test, then the ragged end
    while u0 + Int32(NU) <= nu
        acc = qstep(
            acc, P, SO, x, xs, u0, j0, nu, nout,
            Val(BITS), Val(UW), Val(UPG), Val(NU), Val(C), Val(false)
        )
        u0 += Int32(32 * NU)
    end
    if u0 < nu
        acc = qstep(
            acc, P, SO, x, xs, u0, j0, nu, nout,
            Val(BITS), Val(UW), Val(UPG), Val(NU), Val(C), Val(true)
        )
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
function qembed_kernel!(
            out, P, SO, tokens, ::Val{BITS}, ::Val{G}
        ) where {BITS, G}
    idx = Int32(thread_position_in_grid().x)
    h   = Int32(size(out, 1))
    if idx <= Int32(length(out))
        i      = (idx - Int32(1)) % h
        t      = (idx - Int32(1)) ÷ h + Int32(1)
        col    = @inbounds tokens[t] + Int32(1)
        code   = code_at(P, i, col, Val(BITS))
        sc, of = unpack_params(@inbounds SO[i ÷ Int32(G) + Int32(1), col])
        @inbounds out[idx] = sc * Float32(code) + of
    end
    return
end

# The codes of a unit as Float16, to out[base + 1:base + UC, col].
@inline function unit_store!(
            out, ws::NTuple{UW, UInt32}, base, col, sc, of, ::Val{BITS}
        ) where {UW, BITS}
    UC   = 32 * UW ÷ BITS
    mask = UInt32((1 << BITS) - 1)
    ntuple(Val(UC)) do k
        p  = BITS * (k - 1)
        wi = p ÷ 32 + 1
        sh = p % 32
        c  = @inbounds ws[wi] >> UInt32(sh)
        if sh + BITS > 32
            c |= @inbounds ws[wi + 1] << UInt32(32 - sh)
        end
        @inbounds out[base + Int32(k), col] = Float16(sc * Float32(c & mask) + of)
        nothing
    end
    return nothing
end

# The whole matrix as Float16, (in, out). A thread writes one group: its
# scale and offset are read once and the codes come a unit at a time, as in
# the product. One thread for each weight, with a division to find its
# place, was 6 to 8 times slower (docs/measurements.md, section 10).
function expand_kernel!(
            out, P, SO, ::Val{BITS}, ::Val{UW}, ::Val{UPG}
        ) where {BITS, UW, UPG}
    idx = Int32(thread_position_in_grid().x) - Int32(1)
    ng  = Int32(size(SO, 1))
    UC  = 32 * UW ÷ BITS
    if idx < Int32(length(SO))
        g      = idx % ng
        col    = idx ÷ ng + Int32(1)
        sc, of = unpack_params(@inbounds SO[g + Int32(1), col])
        for q in Int32(0):Int32(UPG - 1)
            u  = g * Int32(UPG) + q
            ws = ntuple(
                i -> @inbounds(P[u * Int32(UW) + Int32(i), col]), Val(UW)
            )
            unit_store!(out, ws, u * Int32(UC), col, sc, of, Val(BITS))
        end
    end
    return
end

# ---- operations ------------------------------------------------------------

function group_sums(Q::QMat, x)
    ng = Q.in ÷ Q.group
    xs = alloc(ng)
    launch(
        group_sums_kernel!, xs, x,
        Float32(unit_codes(Q.bits)) / Float32(Q.group), Val(Q.group);
        threads = 128, groups = cld(ng, 128)
    )
    return xs
end

# Units a lane takes a step, outputs a simdgroup computes, simdgroups in a
# threadgroup, for each width.
const Q_TUNE = Dict(
    4 => (nu = 2, c = 2, s = 4),
    5 => (nu = 1, c = 2, s = 4),
    6 => (nu = 1, c = 1, s = 2),
    8 => (nu = 4, c = 1, s = 4),
)

function qgemv!(y, Q::QMat, x, xs; tune = Q_TUNE[Q.bits])
    uw = unit_words(Q.bits)
    launch(
        qgemv_kernel!, y, Q.codes, Q.params, x, xs,
        Val(Q.bits), Val(uw), Val(Q.group ÷ unit_codes(Q.bits)),
        Val(tune.nu), Val(tune.c), Val(tune.s);
        threads = 32tune.s, groups = cld(size(Q, 2), tune.s * tune.c)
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
    n  = Q.in * size(Q, 2)
    s  = scratch(n)
    W  = reshape(view(s, 1:n), Q.in, size(Q, 2))
    ng = length(Q.params)
    launch(
        expand_kernel!, W, Q.codes, Q.params, Val(Q.bits),
        Val(unit_words(Q.bits)), Val(Q.group ÷ unit_codes(Q.bits));
        threads = 256, groups = cld(ng, 256)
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
# The sums are scaled for the width (`group_sums`), so the widths must agree
# as well as the groups.
function lLLM.linears(x::MtlMatrix{Float32}, Ws::QMat...)
    same = all(W -> W.group == Ws[1].group && W.bits == Ws[1].bits, Ws)
    if size(x, 2) == 1 && same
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
