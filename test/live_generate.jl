# Generation with the real Qwen3-0.6B: greedy tokens against `transformers`,
# and the reuse of the context in a conversation.

using JSON

dir = model_dir("Qwen/Qwen3-0.6B")
@test dir !== nothing

if dir !== nothing
    model = load_model(dir)
    tok   = load_tokenizer(dir)
    cases = JSON.parsefile(joinpath(FIXTURES, "generate_cases_qwen3.json"))

    function common_prefix(a, b)
        n = 0
        while n < min(length(a), length(b)) && a[n + 1] == b[n + 1]
            n += 1
        end
        return n
    end

    @testset "greedy generation equals transformers: $name" for name in
            ["plain", "chat"]
        case = cases[name]
        ids  = Int32.(case["ids"])
        @test encode(tok, case["prompt"]) == ids

        ctx    = Context(model)
        pieces = String[]
        r      = generate(
            ctx, tok, ids;
            max_tokens = 48, on_text = p -> push!(pieces, p)
        )
        @test r.tokens == case["tokens"]
        @test r.finish == :length
        @test r.text == case["text"]
        @test join(pieces) == r.text
        @test length(ctx.tokens) == length(ids) + 48
        @test length(ctx.cache) == length(ctx.tokens)
        @info "greedy run" name prompt = r.prompt_tokens prefill_s =
            r.prefill_seconds decode_tokens_per_s = 48 / r.decode_seconds

        # the same prompt in chunks of 7 gives the same tokens
        r7 = generate(Context(model), tok, ids; max_tokens = 48, chunk = 7)
        @test r7.tokens == r.tokens
    end

    @testset "a conversation reuses the context" begin
        messages = [
            ChatMessage(:system, "You are a helpful assistant."),
            ChatMessage(:user, "What is the capital of France? One word."),
        ]
        ctx = Context(model)
        ids = encode(tok, render_prompt(:qwen3, messages; thinking = false))
        r1  = generate(ctx, tok, ids; max_tokens = 100)
        @test r1.finish == :stop
        @test r1.cached_tokens == 0
        @test occursin("Paris", r1.text)
        held = copy(ctx.tokens)
        @test held == vcat(ids, r1.tokens, model.config.eos_token_ids[1:1])

        parser = StreamParser(:qwen3)
        events = vcat(feed!(parser, r1.text), finish!(parser))
        answer = join(e.text for e in events if e isa TextEvent)
        @test answer == strip(r1.text)
        push!(messages, ChatMessage(:assistant, answer))
        push!(messages, ChatMessage(:user, "And of Italy? One word."))
        ids2 = encode(tok, render_prompt(:qwen3, messages; thinking = false))

        # Qwen3's template leaves the empty `<think>` block out of an
        # earlier assistant turn, so the re-rendered history is the old
        # context only up to `assistant\n`
        want = common_prefix(held, ids2)
        @test want < length(held)
        @test want > length(ids) - 8
        r2 = generate(ctx, tok, ids2; max_tokens = 100)
        @test r2.cached_tokens == want
        @test r2.prompt_tokens == length(ids2)
        @test occursin("Rome", r2.text)
        @test length(ctx.cache) == length(ctx.tokens)
    end

    @testset "the next turn after the end token reuses all of it" begin
        # a prompt that holds the first turn as the model produced it
        messages = [ChatMessage(:user, "What is the capital of France? One word.")]
        ctx = Context(model)
        ids = encode(tok, render_prompt(:qwen3, messages; thinking = false))
        r1  = generate(ctx, tok, ids; max_tokens = 100)
        @test r1.finish == :stop
        turn2 = vcat(
            ids, r1.tokens,
            encode(tok, "<|im_end|>\n<|im_start|>user\nAnd Italy?<|im_end|>\n"),
            encode(tok, "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        )
        r2 = generate(ctx, tok, turn2; max_tokens = 3)
        @test r2.cached_tokens == length(ids) + length(r1.tokens) + 1
    end
end
