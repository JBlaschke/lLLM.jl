# `generate` on the GPU (docs/architecture.md, sections 14 and 15) against
# the same code on the CPU with the same (Float16-rounded) weights.

using JSON
using Random

Metal.allowscalar(false)

dir = joinpath(FIXTURES, "tiny-qwen3")
tok = load_tokenizer(joinpath(FIXTURES, "tiny-tokenizer"))

rounded(x) = Float32.(Float16.(x))

function rounded_model(m)
    layers = [
        LayerWeights(
            L.attn_norm, rounded(L.q), rounded(L.k), rounded(L.v),
            rounded(L.o), L.q_norm, L.k_norm, L.mlp_norm,
            rounded(L.gate), rounded(L.up), rounded(L.down)
        ) for L in m.layers
    ]
    embed = rounded(m.embed)
    return Model(m.config, embed, layers, m.final_norm, embed, m.rope)
end

cpu = rounded_model(load_model(dir))
gpu = load_model(dir; device = :metal)

@testset "greedy tokens equal the CPU's" begin
    cases = JSON.parsefile(joinpath(FIXTURES, "generate_cases_tiny.json"))
    for case in cases
        ids = Int32.(case["ids"])
        a   = generate(Context(gpu), tok, ids; max_tokens = 40)
        b   = generate(Context(cpu), tok, ids; max_tokens = 40)
        @test a.tokens == b.tokens
        @test a.text == b.text
        @test a.finish == b.finish
    end
    for seed in 1:4
        ids = Int32.(rand(Xoshiro(seed), 0:255, 12))
        a   = generate(Context(gpu), tok, ids; max_tokens = 30, chunk = 5)
        b   = generate(Context(cpu), tok, ids; max_tokens = 30)
        @test a.tokens == b.tokens
    end
end

@testset "the context on the GPU" begin
    ids = Int32.(rand(Xoshiro(3), 0:255, 20))
    ctx = Context(gpu)
    r1  = generate(ctx, tok, ids; max_tokens = 10)
    @test length(ctx.cache) == length(ctx.tokens)
    @test ctx.tokens == vcat(ids, r1.tokens)
    r2  = generate(ctx, tok, ids; max_tokens = 10)
    @test r2.cached_tokens == 20
    @test r2.tokens == r1.tokens
    logits = prefill!(ctx, ids[1:10])
    @test logits isa Vector{Float32}
    @test length(logits) == 256
end

@testset "stop strings and callbacks" begin
    ids  = Int32.(rand(Xoshiro(5), 0:255, 9))
    full = generate(Context(gpu), tok, ids; max_tokens = 30)
    @test length(collect(full.text)) > 6
    stop = join(collect(full.text)[3:5])
    pieces = String[]
    r = generate(
        Context(gpu), tok, ids;
        max_tokens = 30, stop = [stop], on_text = p -> push!(pieces, p)
    )
    @test r.finish == :stop_sequence
    @test r.text == full.text[1:first(findfirst(stop, full.text)) - 1]
    @test join(pieces) == r.text
end

@testset "seeded sampling repeats" begin
    ids  = Int32.(rand(Xoshiro(10), 0:255, 7))
    para = SamplingParams(temperature = 3.0, top_k = 40, top_p = 0.95)
    run(seed) = generate(
        Context(gpu), tok, ids;
        max_tokens = 24, sampling = para, rng = Xoshiro(seed)
    )
    a = run(1)
    b = run(1)
    c = run(2)
    @test length(a.tokens) == 24
    @test a.tokens == b.tokens
    @test a.tokens != c.tokens
    greedy = generate(Context(gpu), tok, ids; max_tokens = 24)
    @test greedy.tokens != a.tokens
end
