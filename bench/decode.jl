# Speed of `generate` on the GPU: load time, 2000-token prefill rate and the
# decode rate of a greedy 256-token answer after a prompt of about 200 tokens.
#
#     julia -t 10 --project=bench bench/decode.jl [--model NAME] [--runs N]
#
# Prints one line, for pasting into docs/measurements.md. Needs Metal.jl 1.13.

using Metal
using lLLM

function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

function main()
    name = option("--model", "Qwen/Qwen3-0.6B")
    runs = parse(Int, option("--runs", "5"))
    dir  = model_dir(name)
    dir === nothing && error("model $name is not in the cache")

    t0    = time()
    model = load_model(dir; device = :metal)
    tok   = load_tokenizer(dir)
    load  = time() - t0

    story  = "The quick brown fox jumps over the lazy dog near the river bank. "
    text   = "Write a long story about a fox. " * story^12 *
        "Continue the story."
    prompt = encode(tok, text)
    prompt = prompt[1:min(end, 200)]
    long   = Int32[prompt[1 + mod(i, length(prompt))] for i in 0:1999]
    greedy = SamplingParams(temperature = 0.0)

    ctx = Context(model; capacity = 2560)
    generate(ctx, tok, prompt; max_tokens = 8, sampling = greedy)
    Metal.synchronize()

    best    = 0.0
    prefill = 0.0
    count   = 0
    for _ in 1:runs
        ctx = Context(model; capacity = 2560)
        r   = generate(ctx, tok, prompt; max_tokens = 256, sampling = greedy)
        rate = length(r.tokens) / r.decode_seconds
        if rate > best
            best = rate
            count  = length(r.tokens)
        end
        ctx = Context(model; capacity = 2560)
        t   = @elapsed prefill!(ctx, long)
        prefill = max(prefill, length(long) / t)
    end

    up = strip(read(`uptime`, String))
    println(
        name, ": decode ", round(best; digits = 1), " tok/s (", count,
        " tokens after ", length(prompt), "), prefill ",
        round(prefill; digits = 0), " tok/s (2000), load ",
        round(load; digits = 1), " s, memory ",
        round(Sys.maxrss() / 2^30; digits = 2), " GiB; ", up
    )
end

main()
