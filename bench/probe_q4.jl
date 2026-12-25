# Milestone 0, gate: a 4-bit matrix-vector product written in Julia.
#
#     julia -t 10 --project=bench bench/probe_q4.jl            # best variants
#     julia -t 10 --project=bench bench/probe_q4.jl sweep      # all variants
#     julia -t 10 --project=bench bench/probe_q4.jl <name> ... # chosen ones
#
# y[j] = sum_i W[i, j] x[i], W of 4096 inputs and 16384 outputs, quantized in
# groups of g consecutive inputs per output with a Float16 scale and offset,
# w = scale * code + offset, code in 0:15. For one group
#     sum_i w_i x_i = scale * sum_i code_i x_i + offset * sum_i x_i
# and the group sums of x are computed once per product by a small kernel.
#
# Layouts (little endian; code k of a word sits in bits 4k to 4k+3):
#   :simd    P[w, j]  packed words of output j are contiguous: 32 lanes of a
#            simdgroup read 32 neighbouring words (or 2, 4 each) of one output
#   :thread  P[j, w]  the outputs are the fast index: one thread per output,
#            neighbouring threads read neighbouring words
#   SO[g, j] (or SO[j, g]) holds scale in the low and offset in the high
#            16 bits of one UInt32, so that one load fetches both.
using Metal, LinearAlgebra, Printf, Random

const MIN_METAL = v"1.13"
const IN        = 4096
const OUT       = 16384
const COUNT     = 32          # matrices per timing: >= 1 GB of packed codes
const NPARAMS   = 8.2e9       # 8B-class model, parameters read per token
const GATE      = 2.0e11
const TARGET    = 3.3e11

function check_environment()
    v = pkgversion(Metal)
    println("Metal.jl $v, device ", Metal.device().name,
        ", Threads.nthreads() = ", Threads.nthreads())
    if v < MIN_METAL
        error("Metal.jl $v is 5 to 11 times slower; need $MIN_METAL or later")
    end
    return nothing
end

best(f, n) = minimum(@elapsed(f()) for _ in 1:n)

# ---- quantization on the CPU -----------------------------------------------

# codes (IN, OUT) in 0:15, scale and offset (IN / g, OUT) as Float16
function quantize(W::Matrix{Float32}, g)
    nin, nout = size(W)
    ng        = nin ÷ g
    codes     = Matrix{UInt8}(undef, nin, nout)
    scale     = Matrix{Float16}(undef, ng, nout)
    offset    = Matrix{Float16}(undef, ng, nout)
    Threads.@threads for j in 1:nout
        for k in 1:ng
            r  = (k - 1) * g + 1:k * g
            lo = minimum(view(W, r, j))
            hi = maximum(view(W, r, j))
            s  = Float16((hi - lo) / 15)
            o  = Float16(lo)
            sf = Float32(s)
            of = Float32(o)
            for i in r
                c = sf == 0 ? 0f0 : round((W[i, j] - of) / sf)
                codes[i, j] = UInt8(clamp(c, 0f0, 15f0))
            end
            scale[k, j]  = s
            offset[k, j] = o
        end
    end
    return codes, scale, offset
end

function dequantize(codes, scale, offset, g)
    W = Matrix{Float32}(undef, size(codes))
    Threads.@threads for j in 1:size(codes, 2)
        for i in 1:size(codes, 1)
            k       = (i - 1) ÷ g + 1
            W[i, j] = Float32(scale[k, j]) * codes[i, j] + Float32(offset[k, j])
        end
    end
    return W
end

# eight codes to a UInt32, input 8w + k in bits 4k; shape (IN / 8, OUT)
function pack32(codes)
    nw = size(codes, 1) ÷ 8
    P  = Matrix{UInt32}(undef, nw, size(codes, 2))
    Threads.@threads for j in 1:size(codes, 2)
        for w in 1:nw
            word = UInt32(0)
            for k in 0:7
                word |= UInt32(codes[8 * (w - 1) + k + 1, j]) << (4 * k)
            end
            P[w, j] = word
        end
    end
    return P
end

function pack_so(scale, offset)
    return @. UInt32(reinterpret(UInt16, scale)) |
        (UInt32(reinterpret(UInt16, offset)) << 16)
end

# ---- kernels ---------------------------------------------------------------

@inline function simd_sum(v::Float32)
    v += simd_shuffle_xor(v, 0x10)
    v += simd_shuffle_xor(v, 0x08)
    v += simd_shuffle_xor(v, 0x04)
    v += simd_shuffle_xor(v, 0x02)
    v += simd_shuffle_xor(v, 0x01)
    return v
end

@inline simd_sums(acc::NTuple{C,Float32}) where {C} =
    ntuple(c -> simd_sum(acc[c]), Val(C))

@inline half(bits) = reinterpret(Float16, UInt16(bits))

# group sums of x, xs[k] = scale * sum of x over group k. The kernels add
# the offset term once per packed word, so the caller passes scale = 1 / (words
# per group).
function group_sums!(xs, x, scale, ::Val{G}) where {G}
    k = Int32(thread_position_in_grid().x)
    if k <= length(xs)
        a = 0f0
        for i in Int32(1):Int32(G)
            a += @inbounds Float32(x[(k - Int32(1)) * Int32(G) + i])
        end
        @inbounds xs[k] = a * scale
    end
    return
end

# sum_k code_k x[base + k] for one packed word; A is the accumulator type
@inline function word_dot(word::T, x, base, ::Type{A}) where {T, A}
    s = zero(A)
    for k in 0:(2 * sizeof(T) - 1)
        c  = (word >> T(4 * k)) & T(0xf)
        s += A(UInt32(c)) * A(@inbounds x[base + Int32(k) + Int32(1)])
    end
    return s
end

# contribution of word w (0-based) of one output, GW words to a group
@inline function word_term(
            word::T, so, xs_g, x, w, ::Val{GW}, ::Type{A}
        ) where {T, GW, A}
    K  = Int32(2 * sizeof(T))
    s  = word_dot(word, x, w * K, A)
    sc = Float32(half(so & 0xffff))
    of = Float32(half(so >> 16))
    return sc * Float32(s) + of * xs_g
end

# one simdgroup computes C outputs; each lane reads NW consecutive words per
# step; a threadgroup holds S simdgroups on different outputs.
@inline function simd_step(
            acc, P, SO, x, xs, w0, j0, ::Val{NW}, ::Val{GW}, ::Val{C}, ::Type{A}
        ) where {NW, GW, C, A}
    return ntuple(Val(C)) do c
        col = j0 + Int32(c)
        a   = acc[c]
        for q in Int32(0):Int32(NW - 1)
            w    = w0 + q
            g    = w ÷ Int32(GW)
            word = @inbounds P[w + Int32(1), col]
            so   = @inbounds SO[g + Int32(1), col]
            xg   = @inbounds xs[g + Int32(1)]
            a   += word_term(word, so, xg, x, w, Val(GW), A)
        end
        a
    end
end

function q4_simd!(
            y, P, SO, x, xs,
            ::Val{NW}, ::Val{GW}, ::Val{C}, ::Val{S}, ::Type{A}
        ) where {NW, GW, C, S, A}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    tg   = Int32(threadgroup_position_in_grid().x) - Int32(1)
    j0   = (tg * Int32(S) + sg) * Int32(C)
    nw   = Int32(size(P, 1))
    acc  = ntuple(_ -> 0f0, Val(C))
    w0   = lane * Int32(NW)
    while w0 < nw
        acc = simd_step(acc, P, SO, x, xs, w0, j0, Val(NW), Val(GW), Val(C), A)
        w0 += Int32(32 * NW)
    end
    total = simd_sums(acc)
    for c in 1:C
        if lane == Int32(c - 1)
            @inbounds y[j0 + Int32(c)] = total[c]
        end
    end
    return
end

# one thread per output; P and SO have the outputs as the fast index
function q4_thread!(
            y, P, SO, x, xs, ::Val{GW}, ::Type{A}
        ) where {GW, A}
    j = Int32(thread_position_in_grid().x)
    if j <= Int32(length(y))
        nw  = Int32(size(P, 2))
        acc = 0f0
        for w in Int32(0):(nw - Int32(1))
            g    = w ÷ Int32(GW)
            word = @inbounds P[j, w + Int32(1)]
            so   = @inbounds SO[j, g + Int32(1)]
            xg   = @inbounds xs[g + Int32(1)]
            acc += word_term(word, so, xg, x, w, Val(GW), A)
        end
        @inbounds y[j] = acc
    end
    return
end

# the earlier plain Float16 kernel of bench/feasibility_probe.jl
function dot_rows!(y, Wt, x)
    i = thread_position_in_grid().x
    n = size(Wt, 1) % UInt32
    if i <= length(y)
        a = 0f0
        b = 0f0
        c = 0f0
        d = 0f0
        k = UInt32(1)
        @inbounds while k + UInt32(3) <= n
            a += Float32(Wt[k, i])             * Float32(x[k])
            b += Float32(Wt[k + UInt32(1), i]) * Float32(x[k + UInt32(1)])
            c += Float32(Wt[k + UInt32(2), i]) * Float32(x[k + UInt32(2)])
            d += Float32(Wt[k + UInt32(3), i]) * Float32(x[k + UInt32(3)])
            k += UInt32(4)
        end
        @inbounds y[i] = (a + b) + (c + d)
    end
    return
end

# ---- variants --------------------------------------------------------------

# kind :simd or :thread; T word type read; NW words per lane and step;
# C outputs per simdgroup; S simdgroups per threadgroup (threads = 32 S);
# acc the accumulator and x type
struct Variant
    name :: String
    kind :: Symbol
    T    :: DataType
    NW   :: Int
    C    :: Int
    S    :: Int
    acc  :: DataType
end

function vname(kind, T, NW, C, S, acc)
    kind == :thread && return "thread-$(sizeof(T) * 8)-t$(S)-$(acc)"
    return "simd-u$(sizeof(T) * 8)-nw$(NW)-c$(C)-s$(S)-$(acc)"
end

function Variant(kind, T, NW, C, S, acc = Float32)
    return Variant(vname(kind, T, NW, C, S, acc), kind, T, NW, C, S, acc)
end

# the fastest ones, found with `sweep` (docs/measurements.md)
const DEFAULT_VARIANTS = [
    Variant(:simd, UInt64, 2, 1, 4),
    Variant(:simd, UInt32, 2, 2, 4),
    Variant(:simd, UInt32, 4, 1, 4),
]

function sweep_variants()
    vs = Variant[]
    for t in (32, 64, 128, 256)
        push!(vs, Variant(:thread, UInt32, 1, 1, t))
    end
    push!(vs, Variant(:thread, UInt32, 1, 1, 64, Float16))
    for T in (UInt8, UInt16, UInt32, UInt64), NW in (1, 2, 4), C in (1, 2, 4)
        push!(vs, Variant(:simd, T, NW, C, 4))
    end
    for S in (1, 2, 8, 16), (NW, C) in ((1, 1), (2, 2), (4, 1))
        push!(vs, Variant(:simd, UInt32, NW, C, S))
    end
    for (NW, C) in ((1, 1), (2, 2), (4, 1))
        push!(vs, Variant(:simd, UInt32, NW, C, 4, Float16))
    end
    return unique(v -> v.name, vs)
end

# ---- running ---------------------------------------------------------------

struct Quantized
    g       :: Int
    deq     :: Matrix{Float32}
    P32     :: Matrix{UInt32}
    SO      :: Matrix{UInt32}
end

function make_quantized(W, g)
    codes, scale, offset = quantize(W, g)
    return Quantized(
        g, dequantize(codes, scale, offset, g),
        pack32(codes), pack_so(scale, offset)
    )
end

# GPU copies of one layout, COUNT times, in distinct buffers
function upload(q::Quantized, kind, T)
    P = kind == :simd ? q.P32 : permutedims(q.P32)
    S = kind == :simd ? q.SO  : permutedims(q.SO)
    if T != UInt32
        P = reinterpret(T, P)
    end
    P = collect(P)
    base_P  = MtlArray(P)
    base_SO = MtlArray(S)
    Ps  = [copy(base_P) for _ in 1:COUNT]
    SOs = [copy(base_SO) for _ in 1:COUNT]
    Metal.synchronize()
    return Ps, SOs
end

function make_launcher(v::Variant, GW, P, SO, x, xs, y)
    if v.kind == :simd
        kernel = @metal launch = false q4_simd!(
            y, P, SO, x, xs, Val(v.NW), Val(GW), Val(v.C), Val(v.S), v.acc
        )
        return (A, B) -> kernel(
            y, A, B, x, xs, Val(v.NW), Val(GW), Val(v.C), Val(v.S), v.acc;
            threads = 32 * v.S, groups = OUT ÷ (v.S * v.C)
        )
    end
    kernel = @metal launch = false q4_thread!(
        y, P, SO, x, xs, Val(GW), v.acc
    )
    return (A, B) -> kernel(
        y, A, B, x, xs, Val(GW), v.acc;
        threads = v.S, groups = cld(OUT, v.S)
    )
end

function run_variant(v::Variant, q::Quantized, Ps, SOs, xs_dev, x_dev, y, yref)
    g    = q.g
    GW   = g ÷ (2 * sizeof(v.T))
    inv_gw = Float32(1 / GW)
    xs_k   = @metal launch = false group_sums!(
        xs_dev, x_dev, inv_gw, Val(g)
    )
    launch = make_launcher(v, GW, Ps[1], SOs[1], x_dev, xs_dev, y)
    pass = function ()
        xs_k(xs_dev, x_dev, inv_gw, Val(g); threads = 128, groups = 1)
        for i in 1:COUNT
            launch(Ps[i], SOs[i])
        end
        Metal.synchronize()
    end
    pass()
    err = maximum(abs, Array(y) .- yref) / maximum(abs, yref)
    t   = best(pass, 10)
    nbytes = COUNT * (sizeof(Ps[1]) + sizeof(SOs[1]))
    return t, nbytes, err
end

function report(label, t, nbytes, err)
    weights = COUNT * IN * OUT / t
    @printf(
        "%-30s g=%-2s %7.2f ms %6.1f GB/s %8.3e w/s %6.1f tok/s(8B) err %.1e\n",
        label[1], label[2], 1e3 * t, nbytes / t / 1e9,
        weights, weights / NPARAMS, err
    )
    return weights
end

function main(args)
    check_environment()
    Random.seed!(1)
    names = String[a for a in args]
    sweep = "sweep" in names
    variants = sweep ? sweep_variants() : DEFAULT_VARIANTS
    if !isempty(names) && !sweep
        pool     = sweep_variants()
        variants = filter(v -> v.name in names, pool)
        isempty(variants) && error("no such variant; names: ",
            join((v.name for v in pool), ", "))
    end

    x    = randn(Float32, IN)
    xh   = Float16.(x)
    x_f  = MtlArray(x)
    x_h  = MtlArray(xh)
    y    = Metal.zeros(Float32, OUT)

    println("== baselines: Float16, 16384 x 4096, 8 matrices (1 GB) ==")
    hostW = rand(Float16, OUT, IN)       # (out, in): the library gemv shape
    mats  = [MtlArray(hostW) for _ in 1:8]
    tmats = [MtlArray(permutedims(hostW)) for _ in 1:8]
    yh    = Metal.zeros(Float16, OUT)
    lib   = function ()
        for A in mats
            mul!(yh, A, x_h)
        end
        Metal.synchronize()
    end
    lib()
    t_lib = best(lib, 10)
    w_lib = 8 * IN * OUT / t_lib
    @printf("library mul! Float16          %7.2f ms %6.1f GB/s %8.3e w/s\n",
        1e3 * t_lib, 8 * 2 * IN * OUT / t_lib / 1e9, w_lib)
    kern = @metal launch = false dot_rows!(y, tmats[1], x_h)
    jl   = function ()
        for A in tmats
            kern(y, A, x_h; threads = 256, groups = cld(OUT, 256))
        end
        Metal.synchronize()
    end
    jl()
    t_jl = best(jl, 10)
    w_jl = 8 * IN * OUT / t_jl
    @printf("plain Julia kernel Float16    %7.2f ms %6.1f GB/s %8.3e w/s\n",
        1e3 * t_jl, 8 * 2 * IN * OUT / t_jl / 1e9, w_jl)
    mats = tmats = nothing
    GC.gc()
    println()

    println("== 4-bit, $(COUNT) matrices of $IN x $OUT ==")
    W = randn(Float32, IN, OUT) .* 0.02f0
    results = Tuple{String,Int,Float64}[]
    for g in (32, 64)
        q    = make_quantized(W, g)
        yref = Float32.(q.deq' * x)
        xs   = Metal.zeros(Float32, IN ÷ g)
        for (kind, T) in unique((v.kind, v.T) for v in variants)
            Ps, SOs = upload(q, kind, T)
            for v in filter(v -> (v.kind, v.T) == (kind, T), variants)
                xk = v.acc == Float16 ? x_h : x_f
                r  = try
                    t, nbytes, err = run_variant(v, q, Ps, SOs, xs, xk, y, yref)
                    w = report((v.name, g), t, nbytes, err)
                    err < 1e-3 || println("    ERROR TOO LARGE: $err")
                    w
                catch e
                    println(v.name, " g=$g failed: ",
                        first(sprint(showerror, e, catch_backtrace()), 1500))
                    0.0
                end
                push!(results, (v.name, g, r))
            end
            Ps = SOs = nothing
            GC.gc()
        end
    end
    println()
    println("== gate ==")
    top = maximum(r[3] for r in results)
    for (n, g, r) in results
        if r == top
            @printf("fastest: %s g=%d  %.3e weights/s = %.1f tok/s (8B)\n",
                n, g, r, r / NPARAMS)
        end
    end
    @printf("library Float16 %.3e, plain Julia Float16 %.3e weights/s\n",
        w_lib, w_jl)
    @printf("gate %.1e: %s; target %.1e: %s\n", GATE,
        top >= GATE ? "MET" : "NOT MET", TARGET, top >= TARGET ? "met" : "not met")
    return nothing
end

main(ARGS)
