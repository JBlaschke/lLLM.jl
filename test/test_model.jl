# The reference model on the tiny random Qwen3 of the fixtures, against
# the logits PyTorch computed (docs/architecture.md, section 13).

using JSON
using Random

dir   = joinpath(FIXTURES, "tiny-qwen3")
model = load_model(dir)
cases = JSON.parsefile(joinpath(FIXTURES, "model_cases_tiny.json"))
st    = open_safetensors(joinpath(FIXTURES, "model_cases_tiny.safetensors"))

tokens(case) = Int32.(case["tokens"])
expected(case) = tensor(st, case["name"], Float32)
maxdiff(a, b) = maximum(abs, a - b)

@testset "load_model" begin
    cfg = model.config
    @test model.head === model.embed
    @test size(model.embed) == (64, 256)
    @test length(model.layers) == 2
    L = model.layers[1]
    @test size(L.q) == (64, 96)        # 4 heads * 24, not hidden
    @test size(L.k) == size(L.v) == (64, 48)
    @test size(L.o) == (96, 64)
    @test size(L.q_norm) == (24,)
    @test size(L.gate) == size(L.up) == (64, 32)
    @test size(L.down) == (32, 64)
    @test size(model.rope.cos) == (12, cfg.max_positions)
    @test !all(==(1f0), L.attn_norm)

    cache = KVCache(model)
    @test capacity(cache) == 512       # clamped to max_positions
    @test KVCache(model; capacity = 8).max_positions == 512
    @test size(KVCache(model; capacity = 8).k[2]) == (24, 2, 8)
end

@testset "load_model errors" begin
    mktempdir() do tmp
        cp(joinpath(dir, "config.json"), joinpath(tmp, "config.json"))
        @test_throws ArgumentError load_model(tmp)       # no weights
        @test_throws ArgumentError load_model(joinpath(tmp, "none"))
    end
end

@testset "untied head is loaded, not shared" begin
    mktempdir() do tmp
        w = open_safetensors(joinpath(dir, "model.safetensors"))
        tensors = Pair{String, Any}[
            name => tensor(w, name, Float32) for name in sort!(collect(keys(w)))
        ]
        write_safetensors(joinpath(tmp, "model.safetensors"), tensors)
        cfg = JSON.parsefile(joinpath(dir, "config.json"))
        cfg["tie_word_embeddings"] = false
        write(joinpath(tmp, "config.json"), JSON.json(cfg))
        @test_throws FormatError load_model(tmp)         # lm_head missing

        head = tensor(w, "model.embed_tokens.weight", Float32)
        push!(tensors, "lm_head.weight" => copy(head))
        write_safetensors(joinpath(tmp, "model.safetensors"), tensors)
        m = load_model(tmp)
        @test m.head !== m.embed
        @test m.head == m.embed
        case = cases[3]
        a = forward!(m, KVCache(m), tokens(case))
        b = forward!(model, KVCache(model), tokens(case))
        @test maxdiff(a, b) < 1e-6
    end
end

@testset "logits equal PyTorch's" begin
    for case in cases
        ids  = tokens(case)
        want = expected(case)
        @test size(want) == (256, length(ids))
        got  = forward!(model, KVCache(model), ids; all_logits = true)
        @test size(got) == size(want)
        @test maxdiff(got, want) < 1e-4
        last = forward!(model, KVCache(model), ids)
        @test last isa Vector{Float32}
        @test maxdiff(last, want[:, end]) < 1e-4
    end
end

# one call, token by token, and in uneven chunks must agree
@testset "chunking and the cache" begin
    ids  = tokens(cases[end])
    want = expected(cases[end])
    T    = length(ids)

    cache = KVCache(model; capacity = 4)     # grows while running
    each  = reduce(
        hcat,
        [forward!(model, cache, ids[t:t]) for t in 1:T]
    )
    @test length(cache) == T
    @test capacity(cache) >= T
    @test maxdiff(each, want) < 1e-4

    for sizes in ([1, 2, 3, 5, 8, 13, 32], [63, 1], [10, 54], [1, 63])
        @test sum(sizes) == T
        cache = KVCache(model; capacity = 3)
        parts = Matrix{Float32}[]
        pos   = 0
        for s in sizes
            chunk = ids[pos + 1:pos + s]
            push!(parts, forward!(model, cache, chunk; all_logits = true))
            pos += s
        end
        @test length(cache) == T
        @test maxdiff(reduce(hcat, parts), want) < 1e-4
    end
end

@testset "truncate! then continue equals a fresh run" begin
    ids   = tokens(cases[end])
    fresh = forward!(model, KVCache(model), ids[1:30])

    cache = KVCache(model)
    forward!(model, cache, ids)
    truncate!(cache, 20)
    other = Int32.(mod.(ids[21:30] .+ 7, 256))
    forward!(model, cache, other)             # something else at 20 to 29
    truncate!(cache, 20)
    @test length(cache) == 20
    again = forward!(model, cache, ids[21:30])
    @test length(cache) == 30
    @test maxdiff(again, fresh) < 1e-4

    empty!(cache)
    @test maxdiff(forward!(model, cache, ids[1:30]), fresh) < 1e-4
end

@testset "limits and arguments" begin
    cache = KVCache(model; capacity = 8)
    forward!(model, cache, Int32[1, 2, 3])
    @test length(cache) == 3
    @test_throws ArgumentError forward!(model, cache, zeros(Int32, 510))
    @test length(cache) == 3                  # unchanged by the failure
    forward!(model, cache, zeros(Int32, 509))
    @test length(cache) == 512
    @test_throws ArgumentError forward!(model, cache, Int32[0])
    @test_throws ArgumentError forward!(model, KVCache(model), Int32[])
    @test_throws ArgumentError forward!(model, KVCache(model), Int32[256])
    @test_throws ArgumentError forward!(model, KVCache(model), Int32[-1])
end

@testset "trace" begin
    names = String[]
    sizes = Tuple[]
    trace = (name, x) -> (push!(names, name); push!(sizes, size(x)))
    forward!(model, KVCache(model), Int32[5, 6, 7]; trace)
    @test names == ["embed", "layers.0", "layers.1"]
    @test all(==((64, 3)), sizes)
end
