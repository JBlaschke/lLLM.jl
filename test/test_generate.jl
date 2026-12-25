# Context, prefill! and generate (docs/architecture.md, section 14), on the
# tiny random Qwen3 and the tiny tokenizer of the fixtures, and on a
# scripted stand-in model that forces the tokens that come out.

using JSON
using Random

tiny = load_model(joinpath(FIXTURES, "tiny-qwen3"))
tok  = load_tokenizer(joinpath(FIXTURES, "tiny-tokenizer"))

const IM_END = Int32(1002)       # <|im_end|>, special
const EOT    = Int32(1000)       # <|endoftext|>, special

# Counts what `forward!` is asked to run; `fail_at` is the number of the
# call (1-based, 0 = never) that raises an error before doing anything.
mutable struct Counted{M}
    inner::M
    config::ModelConfig
    calls::Vector{Vector{Int32}}
    fail_at::Int
end

Counted(m) = Counted(m, m.config, Vector{Int32}[], 0)

lLLM.KVCache(m::Counted; capacity = 4096) = KVCache(m.inner; capacity)

function lLLM.forward!(m::Counted, cache, tokens; kwargs...)
    push!(m.calls, collect(Int32, tokens))
    length(m.calls) == m.fail_at && error("forward! failed on purpose")
    return forward!(m.inner, cache, tokens; kwargs...)
end

positions(m::Counted) = sum(length, m.calls; init = 0)

# Returns, after the prompt, the tokens of `script` one by one (the last
# one forever): the logits have one large entry.
mutable struct Scripted
    config::ModelConfig
    script::Vector{Int32}
    prompt_len::Int
end

function scripted(script; max_positions = 512, eos = [IM_END])
    config = ModelConfig(
        vocab_size = vocab_size(tok), hidden_size = 1, intermediate_size = 1,
        num_layers = 1, num_heads = 1, max_positions = max_positions,
        eos_token_ids = Int32.(eos)
    )
    return Scripted(config, Int32.(script), 0)
end

function lLLM.KVCache(m::Scripted; capacity = 4096)
    cap = min(capacity, m.config.max_positions)
    return KVCache(
        [zeros(Float32, 1, 1, cap)], [zeros(Float32, 1, 1, cap)],
        0, m.config.max_positions
    )
end

function lLLM.forward!(m::Scripted, cache, tokens; kwargs...)
    n = length(cache) + length(tokens)
    reserve!(cache, n)
    cache.len = n
    next = m.script[clamp(n - m.prompt_len + 1, 1, length(m.script))]
    logits = zeros(Float32, m.config.vocab_size)
    logits[next + 1] = 10
    return logits
end

# Run `generate` on a scripted model with the prompt `prompt`; the script
# is `ids` (then the end token if `eos`).
function run_script(ids; prompt = Int32[10, 11, 12], eos = true, kwargs...)
    model = scripted(eos ? vcat(ids, IM_END) : ids)
    model.prompt_len = length(prompt)
    ctx    = Context(model)
    pieces = String[]
    result = generate(
        ctx, tok, prompt;
        on_text = p -> push!(pieces, p), kwargs...
    )
    return result, ctx, pieces
end

holds_what_cache_holds(ctx) = length(ctx.tokens) == length(ctx.cache)

function fresh_logits(tokens)
    return prefill!(Context(tiny), tokens)
end

maxdiff(a, b) = maximum(abs, a - b)

@testset "prefill!" begin
    rng = Xoshiro(5)
    a   = Int32.(rand(rng, 0:255, 20))
    b   = Int32.(rand(rng, 0:255, 5))

    counted = Counted(tiny)
    ctx     = Context(counted)
    @test isempty(ctx.tokens)
    @test length(ctx.cache) == 0

    # first call: everything runs
    logits = prefill!(ctx, a)
    @test positions(counted) == 20
    @test ctx.tokens == a
    @test holds_what_cache_holds(ctx)
    @test maxdiff(logits, fresh_logits(a)) < 1e-4
    @test size(logits) == (256,)

    # the same list: one position runs again
    empty!(counted.calls)
    logits = prefill!(ctx, a)
    @test counted.calls == [a[20:20]]
    @test ctx.tokens == a
    @test holds_what_cache_holds(ctx)
    @test maxdiff(logits, fresh_logits(a)) < 1e-4

    # an extension: only the new tokens run
    empty!(counted.calls)
    ab     = vcat(a, b)
    logits = prefill!(ctx, ab)
    @test counted.calls == [b]
    @test ctx.tokens == ab
    @test holds_what_cache_holds(ctx)
    @test maxdiff(logits, fresh_logits(ab)) < 1e-4

    # a shortened list: the cache is cut, the last token runs again
    empty!(counted.calls)
    logits = prefill!(ctx, a[1:12])
    @test counted.calls == [a[12:12]]
    @test ctx.tokens == a[1:12]
    @test length(ctx.cache) == 12
    @test maxdiff(logits, fresh_logits(a[1:12])) < 1e-4

    # a diverging list: the common prefix stays
    empty!(counted.calls)
    c      = vcat(a[1:10], Int32[a[11] == 7 ? 8 : 7], b)
    logits = prefill!(ctx, c)
    @test counted.calls == [c[11:end]]
    @test ctx.tokens == c
    @test holds_what_cache_holds(ctx)
    @test maxdiff(logits, fresh_logits(c)) < 1e-4

    # a list with nothing in common
    empty!(counted.calls)
    d      = Int32[a[1] == 3 ? 4 : 3, 9, 9]
    logits = prefill!(ctx, d)
    @test counted.calls == [d]
    @test length(ctx.cache) == 3
    @test maxdiff(logits, fresh_logits(d)) < 1e-4

    # a list that is the whole context plus a longer one
    empty!(counted.calls)
    prefill!(ctx, ab)
    @test positions(counted) == length(ab)
    prefill!(ctx, ab[1:end - 1])
    @test ctx.tokens == ab[1:end - 1]
end

@testset "prefill! chunks" begin
    a    = Int32.(rand(Xoshiro(6), 0:255, 20))
    want = fresh_logits(a)
    for chunk in (1, 3, 7, 20, 21, 512)
        counted = Counted(tiny)
        ctx     = Context(counted)
        logits  = prefill!(ctx, a; chunk)
        @test all(length(c) <= chunk for c in counted.calls)
        @test length(counted.calls) == cld(20, chunk)
        @test reduce(vcat, counted.calls) == a
        @test maxdiff(logits, want) < 1e-4
        @test holds_what_cache_holds(ctx)
    end
    @test_throws ArgumentError prefill!(Context(tiny), a; chunk = 0)
end

@testset "prefill! errors" begin
    a   = Int32.(rand(Xoshiro(7), 0:255, 12))
    ctx = Context(tiny)
    @test_throws ArgumentError prefill!(ctx, Int32[])
    prefill!(ctx, a)

    # more than the model can hold: nothing changes
    @test_throws ArgumentError prefill!(ctx, zeros(Int32, 513))
    @test ctx.tokens == a
    @test holds_what_cache_holds(ctx)
    @test length(prefill!(ctx, zeros(Int32, 512))) == 256
    @test holds_what_cache_holds(ctx)

    # an id outside the vocabulary: the tokens before it may stay
    @test_throws ArgumentError prefill!(ctx, Int32[1, 2, 256])
    @test holds_what_cache_holds(ctx)

    # an error inside a chunk leaves the chunks before it
    counted = Counted(tiny)
    ctx     = Context(counted)
    counted.fail_at = 3
    @test_throws ErrorException prefill!(ctx, a; chunk = 4)
    @test ctx.tokens == a[1:8]
    @test holds_what_cache_holds(ctx)
    counted.fail_at = 0
    empty!(counted.calls)
    logits = prefill!(ctx, a; chunk = 4)
    @test counted.calls == [a[9:12]]
    @test maxdiff(logits, fresh_logits(a)) < 1e-4
end

@testset "greedy generation against PyTorch (tiny model)" begin
    cases = JSON.parsefile(joinpath(FIXTURES, "generate_cases_tiny.json"))
    @test length(cases) == 3
    for case in cases
        ids = Int32.(case["ids"])
        ctx = Context(tiny)
        r   = generate(ctx, tok, ids; max_tokens = 16)
        @test r.tokens == case["tokens"]
        @test r.finish == :length
        @test r.prompt_tokens == length(ids)
        @test r.cached_tokens == 0
        @test r.text == decode(tok, r.tokens)
        @test ctx.tokens == vcat(ids, r.tokens)
        @test holds_what_cache_holds(ctx)
    end
end

@testset "generate runs every generated token" begin
    ids     = Int32.(rand(Xoshiro(8), 0:255, 9))
    counted = Counted(tiny)
    ctx     = Context(counted)
    r       = generate(ctx, tok, ids; max_tokens = 5)
    @test counted.calls[1] == ids
    @test all(length(c) == 1 for c in counted.calls[2:end])
    @test positions(counted) == 9 + 5
    @test ctx.tokens == vcat(ids, r.tokens)
    @test holds_what_cache_holds(ctx)

    # the next turn reuses all of it
    r2 = generate(ctx, tok, vcat(ids, r.tokens, Int32[3, 4]); max_tokens = 1)
    @test r2.cached_tokens == 14
    @test r2.prompt_tokens == 16
end

@testset "finish reasons and the context" begin
    hello = encode(tok, "Hello world")
    @test length(hello) >= 2
    prompt = Int32[10, 11, 12]

    r, ctx, pieces = run_script(hello)
    @test r.finish == :stop
    @test r.tokens == hello
    @test r.text == "Hello world"
    @test join(pieces) == r.text
    @test !any(==(IM_END), r.tokens)
    @test !occursin("<|im_end|>", r.text)
    @test ctx.tokens == vcat(prompt, hello, IM_END)      # end token appended
    @test holds_what_cache_holds(ctx)

    r, ctx, _ = run_script(hello; max_tokens = 2)
    @test r.finish == :length
    @test r.tokens == hello[1:2]
    @test ctx.tokens == vcat(prompt, hello[1:2])
    @test holds_what_cache_holds(ctx)

    r, ctx, pieces = run_script(hello; max_tokens = 0)
    @test r.finish == :length
    @test isempty(r.tokens)
    @test r.text == ""
    @test isempty(pieces)
    @test ctx.tokens == prompt
    @test holds_what_cache_holds(ctx)

    r, ctx, _ = run_script(hello; stop = ["rld"])
    @test r.finish == :stop_sequence
    @test r.text == "Hello wo"
    @test holds_what_cache_holds(ctx)
    @test ctx.tokens[1:length(prompt)] == prompt
    @test ctx.tokens[length(prompt) + 1:end] == r.tokens

    calls = Ref(0)
    r, ctx, _ = run_script(hello; should_stop = () -> (calls[] += 1) > 2)
    @test r.finish == :interrupted
    @test r.tokens == hello[1:2]
    @test calls[] == 3
    @test ctx.tokens == vcat(prompt, hello[1:2])
    @test holds_what_cache_holds(ctx)

    r, ctx, _ = run_script(hello; should_stop = () -> true)
    @test r.finish == :interrupted
    @test isempty(r.tokens)
    @test ctx.tokens == prompt

    # max_tokens wins over should_stop; the end token ends before both
    r, _, _ = run_script(hello; max_tokens = 0, should_stop = () -> true)
    @test r.finish == :length

    # the model's limit: the context is full, so generation ends
    model = scripted(vcat(hello, IM_END); max_positions = 5)
    model.prompt_len = 3
    ctx = Context(model)
    r   = generate(ctx, tok, prompt)
    @test r.finish == :length
    @test r.tokens == hello[1:2]
    @test length(ctx.tokens) == 5
    @test holds_what_cache_holds(ctx)
    @test_throws ArgumentError generate(Context(model), tok, Int32.(1:6))
    r = generate(ctx, tok, Int32.(1:5))
    @test r.finish == :length
    @test isempty(r.tokens)
    @test r.prompt_tokens == 5

    # an end token when the context is full is not appended
    model = scripted(Int32[hello[1], IM_END]; max_positions = 4)
    model.prompt_len = 3
    ctx = Context(model)
    r   = generate(ctx, tok, prompt; max_tokens = 5)
    @test r.finish == :length          # full after the first token
    @test length(ctx.tokens) == 4

    # an empty prompt, a bad max_tokens, an empty stop string
    ctx = Context(scripted(hello))
    @test_throws ArgumentError generate(ctx, tok, Int32[])
    @test_throws ArgumentError generate(ctx, tok, prompt; max_tokens = -1)
    @test_throws ArgumentError generate(ctx, tok, prompt; stop = [""])
    @test isempty(ctx.tokens)
end

@testset "end tokens of the model" begin
    hello = encode(tok, "Hello")
    # any of several end tokens ends generation
    model = scripted(vcat(hello, EOT, hello); eos = [IM_END, EOT])
    model.prompt_len = 1
    r = generate(Context(model), tok, Int32[5])
    @test r.finish == :stop
    @test r.tokens == hello
    @test r.text == "Hello"

    # a special token that is not an end token is generated, and its text
    # is written out
    model = scripted(vcat(hello, EOT, hello, IM_END); eos = [IM_END])
    model.prompt_len = 1
    r = generate(Context(model), tok, Int32[5])
    @test r.finish == :stop
    @test r.text == "Hello<|endoftext|>Hello"
    @test r.tokens == vcat(hello, EOT, hello)
end

@testset "stop strings" begin
    text = "The quick brown fox jumps over the lazy dog"
    ids  = encode(tok, text)
    @test length(ids) >= 8
    bounds = cumsum(ncodeunits(decode(tok, [i])) for i in ids)

    n_inside = 0
    n_cases  = 0
    for len in 1:5, start in 1:ncodeunits(text) - len + 1
        stop = text[start:start + len - 1]
        r, ctx, pieces = run_script(ids; stop = [stop])
        first_at = first(findfirst(stop, text))
        want     = text[1:first_at - 1]
        @test r.finish == :stop_sequence
        @test r.text == want
        @test join(pieces) == want
        @test holds_what_cache_holds(ctx)
        @test ctx.tokens[4:end] == r.tokens
        @test String(copy(codeunits(decode(tok, r.tokens)))) |>
            s -> startswith(s, want)
        n_cases  += 1
        n_inside += !((first_at - 1) in bounds)
    end
    @test n_inside > 20        # many of them start inside a token

    # nothing of the stop string reaches on_text, at any moment
    seen = String[]
    r, _, _ = run_script(
        ids; stop = ["jumps ov"],
        on_text = p -> begin
            push!(seen, p)
            @test !occursin("j", join(seen)) || false
        end
    )
    @test r.text == "The quick brown fox "
    @test join(seen) == "The quick brown fox "
    @test !any(p -> occursin("jump", p), seen)

    # a prefix of a stop string that does not complete is released
    r, _, pieces = run_script(ids; stop = ["foxes", "dogs"])
    @test r.finish == :stop
    @test r.text == text
    @test join(pieces) == text

    # two stop strings: the one that is complete first in the text wins,
    # not the first in the list
    r, _, _ = run_script(ids; stop = ["lazy", "quick"])
    @test r.text == "The "
    @test r.finish == :stop_sequence

    # a stop string that ends the text
    r, _, _ = run_script(ids; stop = ["dog"])
    @test r.text == "The quick brown fox jumps over the lazy "
    @test r.finish == :stop_sequence

    # text held back when the model ends or max_tokens is reached
    r, _, pieces = run_script(ids; stop = ["dogs"], max_tokens = length(ids))
    @test r.text == text
    @test r.finish == :length
    @test join(pieces) == text
    r, _, pieces = run_script(
        ids; stop = ["dogs"], should_stop = let n = Ref(0)
            () -> (n[] += 1) > length(ids)
        end
    )
    @test r.finish == :interrupted
    @test join(pieces) == r.text == text

    # a single string is accepted for `stop`
    r, _, _ = run_script(ids; stop = "brown")
    @test r.text == "The quick "
end

@testset "text is what on_text received" begin
    text = "The quick brown fox"
    r, _, pieces = run_script(encode(tok, text))
    @test join(pieces) == r.text == text
    @test all(!isempty, pieces)
    @test length(pieces) > 1

    r, _, _ = run_script(encode(tok, text); on_text = nothing)
    @test r.text == text

    # without on_text, with the tiny model
    ids = Int32.(rand(Xoshiro(9), 0:255, 6))
    pieces = String[]
    r = generate(
        Context(tiny), tok, ids;
        max_tokens = 30, on_text = p -> push!(pieces, p)
    )
    @test join(pieces) == r.text == decode(tok, r.tokens)
end

@testset "multi-byte characters arrive whole" begin
    text = "h\u00e9llo \u65e5\u672c \U1F600 ok"
    ids  = encode(tok, text)
    @test length(ids) > length(text)           # split into byte tokens
    r, _, pieces = run_script(ids)
    @test r.text == text
    @test join(pieces) == text
    @test all(isvalid, pieces)
    @test !any(p -> occursin('\ufffd', p), pieces)
    @test length(pieces) > 5

    # a stop string made of such characters
    r, _, pieces = run_script(ids; stop = ["\u672c"])
    @test r.text == "h\u00e9llo \u65e5"
    @test join(pieces) == r.text
    r, _, _ = run_script(ids; stop = ["\U1F600"])
    @test r.text == "h\u00e9llo \u65e5\u672c "
    r, _, pieces = run_script(ids; stop = ["\u65e5\u672c \U1F600 o"])
    @test r.text == "h\u00e9llo "
    @test all(isvalid, pieces)

    # an unfinished character at the end becomes U+FFFD, once
    partial = encode(tok, "a\u65e5")
    @test decode(tok, partial[end:end]) == "\ufffd"
    for k in 1:length(partial)
        r, _, pieces = run_script(partial[1:k])
        @test r.text == decode(tok, partial[1:k])
        @test join(pieces) == r.text
    end
    r, _, _ = run_script(partial[1:end - 1])
    @test count('\ufffd', r.text) == 1
end

@testset "added tokens are written out" begin
    text = "<think>\nLet me see.\n</think>\n\nParis\n<tool_call>\n" *
        "{\"name\": \"f\", \"arguments\": {}}\n</tool_call>"
    ids  = encode(tok, text)
    @test token_id(tok, "<think>") in ids
    r, _, pieces = run_script(ids)
    @test r.text == text
    @test join(pieces) == text
    @test r.finish == :stop
    @test !occursin("<|im_end|>", r.text)

    parser = StreamParser(:qwen3)
    events = ParseEvent[]
    for p in pieces
        append!(events, feed!(parser, p))
    end
    append!(events, finish!(parser))
    @test join(e.text for e in events if e isa ReasoningEvent) ==
        "Let me see."
    @test join(e.text for e in events if e isa TextEvent) == "Paris"
    @test [e.call.name for e in events if e isa ToolCallEvent] == ["f"]

    # a tag that a stop string cuts
    r, _, _ = run_script(ids; stop = ["</think>"])
    @test r.text == "<think>\nLet me see.\n"
end

@testset "seeded sampling" begin
    ids  = Int32.(rand(Xoshiro(10), 0:255, 7))
    ctx  = Context(tiny)
    para = SamplingParams(temperature = 3.0, top_k = 40, top_p = 0.95)
    run(seed) = generate(
        ctx, tok, ids;
        max_tokens = 24, sampling = para, rng = Xoshiro(seed)
    )
    a = run(1)
    b = run(1)
    c = run(2)
    @test length(a.tokens) == 24
    @test a.tokens == b.tokens
    @test a.text == b.text
    @test a.tokens != c.tokens
    @test b.cached_tokens == 7                 # the second run reuses it
    @test holds_what_cache_holds(ctx)

    greedy = generate(Context(tiny), tok, ids; max_tokens = 24)
    @test greedy.tokens != a.tokens
    @test greedy.tokens == generate(Context(tiny), tok, ids; max_tokens = 24).tokens
end

@testset "cached_tokens" begin
    hello  = encode(tok, "Hello world")
    prompt = Int32[10, 11, 12]
    model  = scripted(vcat(hello, IM_END))
    ctx    = Context(model)

    model.prompt_len = 3
    r1 = generate(ctx, tok, prompt)
    @test r1.cached_tokens == 0
    @test r1.prompt_tokens == 3

    # the next turn: the old prompt, the answer, the end token, more
    turn2 = vcat(prompt, r1.tokens, IM_END, Int32[20, 21])
    model.prompt_len = length(turn2)
    r2 = generate(ctx, tok, turn2; max_tokens = 1)
    @test r2.cached_tokens == 3 + length(hello) + 1
    @test r2.prompt_tokens == length(turn2)
    @test ctx.tokens[1:length(turn2)] == turn2

    # the same prompt again: all of it counts as cached
    r3 = generate(ctx, tok, turn2; max_tokens = 0)
    @test r3.cached_tokens == length(turn2)

    # a different prompt
    r4 = generate(ctx, tok, Int32[99, 98]; max_tokens = 0)
    @test r4.cached_tokens == 0
    @test ctx.tokens == Int32[99, 98]
    @test r1.prefill_seconds >= 0 && r1.decode_seconds >= 0
end

@testset "the context stays consistent after errors" begin
    ids = Int32.(rand(Xoshiro(11), 0:255, 6))

    # on_text raises in the middle of the answer
    n = Ref(0)
    ctx = Context(tiny)
    @test_throws ErrorException generate(
        ctx, tok, ids;
        max_tokens = 10, on_text = p -> (n[] += 1) == 3 && error("stop it")
    )
    @test holds_what_cache_holds(ctx)
    @test ctx.tokens[1:6] == ids
    @test length(ctx.tokens) >= 8

    # should_stop raises
    k = Ref(0)
    ctx = Context(tiny)
    @test_throws ErrorException generate(
        ctx, tok, ids;
        max_tokens = 10, should_stop = () -> (k[] += 1) == 4 && error("no")
    )
    @test holds_what_cache_holds(ctx)
    @test length(ctx.tokens) == 6 + 3

    # forward! raises while decoding
    counted = Counted(tiny)
    ctx     = Context(counted)
    counted.fail_at = 5
    @test_throws ErrorException generate(ctx, tok, ids; max_tokens = 10)
    @test holds_what_cache_holds(ctx)
    @test length(ctx.tokens) == 6 + 3
    # the logits of the context are those of a fresh run of its tokens
    counted.fail_at = 0
    logits = prefill!(ctx, ctx.tokens)
    @test maxdiff(logits, fresh_logits(ctx.tokens)) < 1e-4
end
