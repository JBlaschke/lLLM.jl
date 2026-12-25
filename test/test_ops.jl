# The reference operations (docs/architecture.md, section 11) against
# direct formulas and against values recorded from PyTorch.

using Random

rng = MersenneTwister(1)

@testset "linear" begin
    W = randn(rng, Float32, 5, 3)
    x = randn(rng, Float32, 5, 4)
    y = linear(W, x)
    @test size(y) == (3, 4)
    for j in 1:3, t in 1:4
        @test y[j, t] ≈ sum(W[i, j] * x[i, t] for i in 1:5)
    end
    @test linear(W, x[:, 2]) ≈ y[:, 2]
end

@testset "rmsnorm" begin
    x   = randn(rng, Float32, 6, 3)
    w   = randn(rng, Float32, 6)
    eps = 1f-5
    y   = rmsnorm(x, w, eps)
    for t in 1:3
        ms = sum(x[i, t]^2 for i in 1:6) / 6
        for i in 1:6
            @test y[i, t] ≈ x[i, t] * w[i] / sqrt(ms + eps)
        end
    end
    h = randn(rng, Float32, 4, 3, 2)
    z = rmsnorm(h, w[1:4], eps)
    for t in 1:2, j in 1:3
        ms = sum(h[i, j, t]^2 for i in 1:4) / 4
        @test z[:, j, t] ≈ h[:, j, t] .* w[1:4] ./ sqrt(ms + eps)
    end
    @test rmsnorm(x[:, 1], w, eps) ≈ y[:, 1]
end

@testset "swiglu" begin
    g = randn(rng, Float32, 7, 2)
    u = randn(rng, Float32, 7, 2)
    y = swiglu(g, u)
    for i in eachindex(g)
        @test y[i] ≈ g[i] / (1 + exp(-g[i])) * u[i]
    end
    @test swiglu(zeros(Float32, 2), ones(Float32, 2)) == zeros(Float32, 2)
end

@testset "embed" begin
    E = randn(rng, Float32, 4, 10)
    @test embed(E, Int32[0, 9, 3, 3]) == E[:, [1, 10, 4, 4]]
    @test embed(E, [2]) == E[:, 3:3]
end

@testset "rope_table" begin
    t = rope_table(8, 10000.0, 6)
    @test size(t.cos) == (4, 6)
    @test t.cos[:, 1] == ones(Float32, 4)
    @test t.sin[:, 1] == zeros(Float32, 4)
    for i in 1:4, p in 0:5
        angle = p / 10000.0^((i - 1) / 4)
        @test t.cos[i, p + 1] ≈ cos(angle)
        @test t.sin[i, p + 1] ≈ sin(angle)
    end
    @test_throws ArgumentError rope_table(7, 10000.0, 3)
end

@testset "rope!" begin
    hd, heads, T, p0 = 8, 3, 4, 2
    table = rope_table(hd, 1000.0, 16)
    x     = randn(rng, Float32, hd, heads, T)
    y     = rope!(copy(x), table, p0)
    h     = hd ÷ 2
    for t in 1:T, j in 1:heads, i in 1:h
        p = p0 + t - 1
        a = p / 1000.0^((i - 1) / h)
        @test y[i, j, t]     ≈ x[i, j, t] * cos(a) - x[i + h, j, t] * sin(a)
        @test y[i + h, j, t] ≈ x[i + h, j, t] * cos(a) + x[i, j, t] * sin(a)
    end
    # a rotation keeps lengths; position 0 changes nothing
    @test sum(abs2, y; dims = 1) ≈ sum(abs2, x; dims = 1)
    z = copy(x[:, :, 1:1])
    @test rope!(copy(z), table, 0) ≈ z
    @test_throws ArgumentError rope!(copy(x), table, 14)
end

# softmax attention written as plainly as possible, one query at a time
function naive_attention(q, k, v, n)
    hd, heads, T = size(q)
    group = heads ÷ size(k, 2)
    out   = zeros(Float32, hd, heads, T)
    for t in 1:T, j in 1:heads
        g       = (j - 1) ÷ group + 1
        visible = n - T + t
        s = [
            sum(q[:, j, t] .* k[:, g, i]) / sqrt(Float32(hd))
            for i in 1:visible
        ]
        p = exp.(s .- maximum(s))
        p ./= sum(p)
        out[:, j, t] = sum(p[i] * v[:, g, i] for i in 1:visible)
    end
    return out
end

@testset "attention" begin
    for (hd, heads, kvh, T, n, cap) in [
                (6, 4, 2, 5, 12, 16), (6, 4, 4, 3, 3, 3),
                (5, 6, 1, 1, 7, 9), (4, 6, 3, 4, 4, 8)
            ]
        q = randn(rng, Float32, hd, heads, T)
        k = randn(rng, Float32, hd, kvh, cap)
        v = randn(rng, Float32, hd, kvh, cap)
        @test attention(q, k, v, n) ≈ naive_attention(q, k, v, n)
    end

    # positions beyond n are never read
    q = randn(rng, Float32, 6, 4, 2)
    k = randn(rng, Float32, 6, 2, 10)
    v = randn(rng, Float32, 6, 2, 10)
    a = attention(q, k, v, 5)
    k[:, :, 6:end] .= NaN32
    v[:, :, 6:end] .= NaN32
    @test attention(q, k, v, 5) == a

    # grouped heads: heads 0,1 share key head 0, heads 2,3 share key head 1
    k2 = zeros(Float32, 6, 2, 5)
    v2 = zeros(Float32, 6, 2, 5)
    v2[:, 1, :] .= 1
    v2[:, 2, :] .= 2
    o = attention(randn(rng, Float32, 6, 4, 1), k2, v2, 5)
    @test o[:, 1:2, 1] == fill(1f0, 6, 2)
    @test o[:, 3:4, 1] == fill(2f0, 6, 2)

    @test_throws ArgumentError attention(q, k, v, 1)
    @test_throws ArgumentError attention(q, k, v, 11)
end

@testset "recorded from PyTorch" begin
    st = open_safetensors(joinpath(FIXTURES, "ops_cases.safetensors"))
    load(name) = tensor(st, name, Float32)

    x     = load("rope_in")
    p0    = Int(raw_tensor(st, "rope_p0")[1])
    table = rope_table(size(x, 1), 10000.0, 64)
    @test size(x) == (24, 4, 7)
    @test maximum(abs, rope!(copy(x), table, p0) - load("rope_out")) < 1e-5

    for i in 0:2
        q   = load("attn$(i)_q")
        k   = load("attn$(i)_k")
        v   = load("attn$(i)_v")
        n   = size(k, 3)
        cap = n + 3
        kc  = fill(NaN32, size(k, 1), size(k, 2), cap)
        vc  = fill(NaN32, size(k, 1), size(k, 2), cap)
        kc[:, :, 1:n] = k
        vc[:, :, 1:n] = v
        out = attention(q, kc, vc, n)
        @test maximum(abs, out - load("attn$(i)_out")) < 1e-5
    end
end
