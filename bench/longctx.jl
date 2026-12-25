# Speed and GPU memory of long contexts: for each length, a prefill of that
# many tokens and 64 greedy tokens after it.
#
#     julia -t 10 --project=bench bench/longctx.jl [--model NAME]
#         [--lengths 2000,4000,6000] [--runs N] [--limit-gb 16]
#
# Prints one line per length, for pasting into docs/measurements.md, with the
# allocated GPU memory (it includes the mapped weights) and `uptime`.
# Stops if the allocated size passes the limit. Needs Metal.jl 1.13.

using Metal
using lLLM

function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

allocated() = Int(Metal.device().currentAllocatedSize)
gib(x)      = round(x / 2^30; digits = 2)

function main()
    name    = option("--model", "Qwen/Qwen3-0.6B")
    lengths = parse.(Int, split(option("--lengths", "2000,4000,6000"), ","))
    runs    = parse(Int, option("--runs", "2"))
    limit   = parse(Float64, option("--limit-gb", "16")) * 2^30
    dir     = model_dir(name)
    dir === nothing && error("model $name is not in the cache")

    model  = load_model(dir; device = :metal)
    tok    = load_tokenizer(dir)
    story  = "The quick brown fox jumps over the lazy dog near the river bank. "
    base   = encode(tok, "Write a long story about a fox. " * story^12)
    greedy = SamplingParams(temperature = 0.0)

    warm = Context(model; capacity = 256)
    generate(warm, tok, base[1:100]; max_tokens = 4, sampling = greedy)
    release!(warm)
    Metal.synchronize()
    println("weights and kernels: ", gib(allocated()), " GiB")

    for n in lengths, run in 1:runs
        prompt = Int32[base[1 + mod(i, length(base))] for i in 0:n - 1]
        c      = Context(model; capacity = 8192)
        t_pre  = @elapsed (prefill!(c, prompt); Metal.synchronize())
        a_pre  = allocated()
        r = generate(
            c, tok, prompt; max_tokens = 64, sampling = greedy
        )
        Metal.synchronize()
        a_end = allocated()
        cache = sum(sizeof, c.cache.k) + sum(sizeof, c.cache.v)
        release!(c)
        Metal.synchronize()
        up = strip(read(`uptime`, String))
        println(
            name, ": ", n, " tokens: prefill ", round(n / t_pre; digits = 0),
            " tok/s, decode ",
            round(length(r.tokens) / r.decode_seconds; digits = 1),
            " tok/s; allocated ", gib(a_pre), " GiB after the prefill, ",
            gib(a_end), " after the answer (cache ", gib(cache), "); ", up
        )
        max(a_pre, a_end) > limit && error("allocated size over the limit")
    end
end

main()
