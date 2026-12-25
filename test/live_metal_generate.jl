# Greedy generation with Qwen3-0.6B on the GPU against `transformers`
# (the cases of live_generate.jl).

using JSON

Metal.allowscalar(false)

dir = model_dir("Qwen/Qwen3-0.6B")
@test dir !== nothing

if dir !== nothing
    model = load_model(dir; device = :metal)
    tok   = load_tokenizer(dir)
    cases = JSON.parsefile(joinpath(FIXTURES, "generate_cases_qwen3.json"))

    @testset "greedy generation equals transformers: $name" for name in
            ["plain", "chat"]
        case = cases[name]
        ids  = Int32.(case["ids"])
        ctx  = Context(model)
        r    = generate(ctx, tok, ids; max_tokens = 48)
        if r.tokens != case["tokens"]
            n = findfirst(i -> r.tokens[i] != case["tokens"][i], 1:48)
            @info "first differing token" name n mine = r.tokens[n] want =
                case["tokens"][n]
            logits = Array(forward!(
                model, KVCache(model), vcat(ids, r.tokens[1:n - 1])
            ))
            order = partialsortperm(logits, 1:5; rev = true)
            @info "largest logits there" order values = logits[order]
        end
        @test r.tokens == case["tokens"]
        @test r.text == case["text"]
        @test r.finish == :length
        @test length(ctx.cache) == length(ids) + 48

        r7 = generate(Context(model), tok, ids; max_tokens = 48, chunk = 7)
        @test r7.tokens == r.tokens
        @info "greedy run" name prefill_s = r.prefill_seconds
        @info "decode rate" name tokens_per_s = 48 / r.decode_seconds
    end
end
