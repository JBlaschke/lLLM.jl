# Milestone 0, optional: a matrix-vector product that reads bfloat16 weights
# (UInt16, the upper half of a Float32) and converts in the kernel, against
# the Float16 library product and the same kernel reading Float16.
#
#     julia -t 10 --project=bench bench/probe_bf16.jl
#
# 16384 outputs, 4096 inputs, 8 matrices (1 GB) per timing, best of 10.
using Metal, LinearAlgebra, Printf, Random

const MIN_METAL = v"1.13"
const OUT       = 16384
const IN        = 4096
const COUNT     = 8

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

@inline function simd_sum(v::Float32)
    v += simd_shuffle_xor(v, 0x10)
    v += simd_shuffle_xor(v, 0x08)
    v += simd_shuffle_xor(v, 0x04)
    v += simd_shuffle_xor(v, 0x02)
    v += simd_shuffle_xor(v, 0x01)
    return v
end

# two weights in one UInt32 word, the first in the low half
@inline lo_weight(word, ::Val{:bf16}) = reinterpret(Float32, word << 16)
@inline hi_weight(word, ::Val{:bf16}) =
    reinterpret(Float32, word & 0xffff0000)
@inline lo_weight(word, ::Val{:f16}) =
    Float32(reinterpret(Float16, UInt16(word & 0xffff)))
@inline hi_weight(word, ::Val{:f16}) =
    Float32(reinterpret(Float16, UInt16(word >> 16)))

# y[j] = sum_i W[i, j] x[i], W as (IN / 2, OUT) UInt32 words; a simdgroup per
# output, each lane NW consecutive words per step
function gemv_words!(y, W, x, ::Val{F}, ::Val{NW}) where {F, NW}
    lane = Int32(thread_index_in_simdgroup()) - Int32(1)
    sg   = Int32(simdgroup_index_in_threadgroup()) - Int32(1)
    tg   = Int32(threadgroup_position_in_grid().x) - Int32(1)
    j    = tg * Int32(4) + sg + Int32(1)
    nw   = Int32(size(W, 1))
    acc  = 0f0
    w0   = lane * Int32(NW)
    while w0 < nw
        for q in Int32(0):Int32(NW - 1)
            w     = w0 + q
            word  = @inbounds W[w + Int32(1), j]
            acc  += lo_weight(word, Val(F)) * @inbounds x[2 * w + Int32(1)]
            acc  += hi_weight(word, Val(F)) * @inbounds x[2 * w + Int32(2)]
        end
        w0 += Int32(32 * NW)
    end
    acc = simd_sum(acc)
    if lane == Int32(0)
        @inbounds y[j] = acc
    end
    return
end

# the earlier plain kernel, one thread per output, UInt16 weights
function dot_rows_bf16!(y, Wt, x)
    i = thread_position_in_grid().x
    n = size(Wt, 1) % UInt32
    if i <= length(y)
        a = 0f0
        b = 0f0
        k = UInt32(1)
        @inbounds while k + UInt32(1) <= n
            a += reinterpret(Float32, UInt32(Wt[k, i]) << 16) * x[k]
            b += reinterpret(Float32, UInt32(Wt[k + UInt32(1), i]) << 16) *
                x[k + UInt32(1)]
            k += UInt32(2)
        end
        @inbounds y[i] = a + b
    end
    return
end

function report(label, t)
    @printf("%-44s %6.2f ms  %6.1f GB/s  %.3e weights/s\n",
        label, 1e3 * t, COUNT * OUT * IN * 2 / t / 1e9, COUNT * OUT * IN / t)
    return COUNT * OUT * IN / t
end

function main()
    check_environment()
    Random.seed!(3)
    x    = randn(Float32, IN)
    x_f  = MtlArray(x)
    x_h  = MtlArray(Float16.(x))
    y32  = Metal.zeros(Float32, OUT)
    yh   = Metal.zeros(Float16, OUT)

    # bfloat16 weights: truncated Float32; Float16 weights of the same values
    Wf   = rand(Float32, IN, OUT) .- 0.5f0
    bits = UInt16.(reinterpret.(UInt32, Wf) .>> 16)
    Wbf  = reinterpret.(Float32, UInt32.(bits) .<< 16)
    Wh   = Float16.(Wf)
    ref_bf = Float32.(Wbf') * x
    ref_h  = Float32.(Wh') * Float32.(Float16.(x))

    tbf = [MtlArray(bits) for _ in 1:COUNT]               # (IN, OUT) UInt16
    thf = [MtlArray(Wh) for _ in 1:COUNT]                 # (IN, OUT) Float16
    wbf = [MtlArray(reinterpret(UInt32, bits)) for _ in 1:COUNT]
    whf = [MtlArray(reinterpret(UInt32, Wh)) for _ in 1:COUNT]
    lib = [MtlArray(permutedims(Wh)) for _ in 1:COUNT]    # (OUT, IN) Float16
    Metal.synchronize()

    rate = Dict{String,Float64}()
    function run(label, pass, yv, ref)
        pass()
        got = Float32.(Array(yv))
        err = maximum(abs, got .- ref) / maximum(abs, ref)
        rate[label] = report(label, best(pass, 10))
        @printf("    relative error %.1e\n", err)
    end

    run("library mul! Float16", function ()
        for A in lib
            mul!(yh, A, x_h)
        end
        Metal.synchronize()
    end, yh, ref_h)

    k1 = @metal launch = false dot_rows_bf16!(y32, tbf[1], x_f)
    run("plain kernel, 1 thread/output, bfloat16", function ()
        for A in tbf
            k1(y32, A, x_f; threads = 256, groups = cld(OUT, 256))
        end
        Metal.synchronize()
    end, y32, ref_bf)

    for (F, ws, ref) in ((:f16, whf, ref_h), (:bf16, wbf, ref_bf)),
            NW in (2, 4)
        k = @metal launch = false gemv_words!(
            y32, ws[1], x_f, Val(F), Val(NW)
        )
        run("simdgroup/output, $F weights, $NW words/lane", function ()
            for A in ws
                k(y32, A, x_f, Val(F), Val(NW); threads = 128, groups = OUT ÷ 4)
            end
            Metal.synchronize()
        end, y32, F == :f16 ? Float32.(Wh') * x : ref)
    end
    return nothing
end

main()
