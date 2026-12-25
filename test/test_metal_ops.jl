# The operations on the GPU (docs/architecture.md, sections 11 and 15)
# against the reference operations on the CPU, on random input. The weights
# are rounded to 16 bits first, so both sides use the same numbers.

using Random

Metal.allowscalar(false)
const E = Base.get_extension(lLLM, :lLLMMetalExt)

rng = MersenneTwister(7)

bf16_bits(x) = UInt16.(reinterpret.(UInt32, x) .>> 16)
from_bits(b) = reinterpret.(Float32, UInt32.(b) .<< 16)
gpu(x)       = MtlArray(x)
function close(a, b; tol = 1e-4)
    return maximum(abs, Array(a) - b) <= tol * max(1, maximum(abs, b))
end

@testset "linear: $name" for (name, round_to) in [
            ("bfloat16", x -> from_bits(bf16_bits(x))),
            ("float16", x -> Float32.(Float16.(x)))
        ]
    for (nin, nout) in [(64, 40), (1024, 300), (130, 7)]
        W  = round_to(randn(rng, Float32, nin, nout))
        Wg = if name == "bfloat16"
            reinterpret(Core.BFloat16, gpu(bf16_bits(W)))
        else
            gpu(Float16.(W))
        end
        x  = randn(rng, Float32, nin)
        X  = randn(rng, Float32, nin, 9)
        @test close(linear(Wg, gpu(x)), linear(W, x))
        @test close(linear(Wg, gpu(X)), linear(W, X))
        @test close(linear(Wg, gpu(X[:, 1:1])), linear(W, X[:, 1:1]))
    end
    W = gpu(Float16.(randn(rng, Float32, 8, 4)))
    @test_throws DimensionMismatch linear(W, gpu(zeros(Float32, 7)))
end

@testset "rmsnorm" begin
    for (rows, cols) in [(1024, 1), (1024, 5), (128, 16), (24, 3), (300, 2)]
        x = randn(rng, Float32, rows, cols)
        w = randn(rng, Float32, rows)
        @test close(rmsnorm(gpu(x), gpu(w), 1f-6), rmsnorm(x, w, 1f-6))
    end
    h = randn(rng, Float32, 128, 16, 3)
    w = randn(rng, Float32, 128)
    @test close(rmsnorm(gpu(h), gpu(w), 1f-6), rmsnorm(h, w, 1f-6))

end

@testset "swiglu and the sum" begin
    g = randn(rng, Float32, 33, 4)
    u = randn(rng, Float32, 33, 4)
    @test close(swiglu(gpu(g), gpu(u)), swiglu(g, u))
    @test close(lLLM._add(gpu(g), gpu(u)), g + u)
end

@testset "embed" begin
    for bits in (true, false)
        E0 = randn(rng, Float32, 48, 30)
        Eg = if bits
            reinterpret(Core.BFloat16, gpu(bf16_bits(E0)))
        else
            gpu(Float16.(E0))
        end
        Er = bits ? from_bits(bf16_bits(E0)) : Float32.(Float16.(E0))
        ids = Int32[0, 29, 5, 5, 17]
        @test Array(embed(Eg, ids)) == embed(Er, ids)
    end
end

@testset "rope!" begin
    table = rope_table(24, 1_000_000.0, 64)
    tg    = RopeTable(gpu(table.cos), gpu(table.sin))
    for p0 in (0, 1, 17, 50)
        x = randn(rng, Float32, 24, 4, 7)
        y = gpu(copy(x))
        rope!(x, table, p0)
        rope!(y, tg, p0)
        @test close(y, x)
    end
    @test_throws ArgumentError rope!(gpu(zeros(Float32, 24, 4, 7)), tg, 60)
end

@testset "attention" begin
    for (hd, heads, kvh, T, n, cap) in [
                (24, 4, 2, 5, 5, 8), (24, 4, 2, 3, 40, 64),
                (128, 16, 8, 1, 200, 256), (128, 16, 8, 17, 100, 128),
                (64, 8, 1, 6, 6, 6), (24, 4, 4, 2, 513, 600),
                # one query over a long context: the keys are cut into pieces
                (128, 16, 8, 1, 3000, 3200), (128, 32, 8, 1, 5000, 5000),
                (64, 8, 8, 1, 1000, 1024), (24, 4, 2, 1, 2000, 2048),
                (24, 6, 2, 1, 2000, 2048),
                # several queries: blocks of 8 by matrix products, and the
                # keys after the last whole block of 8 one by one
                (24, 4, 2, 16, 64, 64), (64, 8, 2, 40, 300, 300),
                (128, 32, 8, 64, 64, 64), (128, 16, 8, 64, 200, 256),
                (128, 16, 8, 512, 2000, 2048), (128, 16, 8, 515, 777, 800)
            ]
        q = randn(rng, Float32, hd, heads, T)
        k = randn(rng, Float32, hd, kvh, cap)
        v = randn(rng, Float32, hd, kvh, cap)
        got  = attention(gpu(q), gpu(k), gpu(v), n)
        want = attention(q, k, v, n)
        @test size(got) == size(want)
        @test close(got, want; tol = 1e-5)
    end
    q = gpu(randn(rng, Float32, 24, 4, 3))
    k = gpu(randn(rng, Float32, 24, 2, 8))
    @test_throws ArgumentError attention(q, k, k, 2)
    @test_throws ArgumentError attention(q, k, k, 9)
end

@testset "the keys and values are stored at a position" begin
    dst = zeros(Float32, 24, 2, 10)
    src = randn(rng, Float32, 24, 2, 3)
    g   = gpu(dst)
    lLLM._store!(g, gpu(src), 4)
    lLLM._store!(dst, src, 4)
    @test Array(g) == dst
    @test_throws BoundsError lLLM._store!(g, gpu(src), 8)
end
