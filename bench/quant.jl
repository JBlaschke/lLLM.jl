# Quantized weights against 16-bit: quality and speed (docs/measurements.md,
# section 10).
#
#     julia -t 10 --project=bench bench/quant.jl MODEL [BITS ...]
#         [--dir DIR] [--ranges search,minmax] [--positions 2048]
#         [--only quality|speed] [--runs 3] [--long 6000]
#
# MODEL is a name in the cache (`Qwen/Qwen3-0.6B`), BITS are 4 and 8 (both
# by default). The quantized models are written to DIR (default: a new
# temporary directory, removed at the end), one for each width and range.
#
# Quality: the logits of the 16-bit model and of each quantized one, on the
# same token sequences: ordinary text from docs/*.md (`--positions` of it
# in all) and, for Qwen3-0.6B, the three fixture prompts. Printed: the share
# of positions with the same top token, the mean and the largest KL
# divergence from the 16-bit distribution, and for the fixture prompts the
# largest difference from the logits `transformers` recorded.
# Speed: decode after a prompt of 200 tokens and after `--long` tokens,
# prefill of 2000 tokens, load time and allocated GPU memory, each beside
# `uptime`. Needs Metal.jl 1.13.

using Metal
using lLLM
using lLLM: JSON

function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

allocated() = Int(Metal.device().currentAllocatedSize)
gib(x)      = round(x / 2^30; digits = 2)
uptime()    = strip(read(`uptime`, String))

const ROOT = dirname(@__DIR__)

# ---- quality ---------------------------------------------------------------

function fixture_prompts(tok)
    path  = joinpath(ROOT, "test", "fixtures", "model_cases_qwen3")
    index = JSON.parsefile(path * ".json")
    st    = open_safetensors(path * ".safetensors")
    idx   = Int.(raw_tensor(st, "indices")) .+ 1
    return [
        (
            name  = "fixture $name",
            ids   = Int32.(raw_tensor(st, "$(name)_ids")),
            want  = tensor(st, "$(name)_logits", Float32),
            index = idx
        ) for name in sort!(collect(keys(index)))
    ]
end

# ordinary English from the documents of the repository, in pieces of `n`
function text_pieces(tok, total, n = 512)
    ids = Int32[]
    for f in sort!(readdir(joinpath(ROOT, "docs"); join = true))
        endswith(f, ".md") || continue
        append!(ids, encode(tok, read(f, String)))
        length(ids) >= total + n && break
    end
    pieces = [ids[i:i + n - 1] for i in 1:n:length(ids) - n + 1]
    return Any[
        (name = "text $i", ids = p, want = nothing, index = nothing)
        for (i, p) in enumerate(pieces[1:min(end, cld(total, n))])
    ]
end

function logits_of(model, ids)
    cache = KVCache(model; capacity = length(ids))
    out   = Array(forward!(model, cache, ids; all_logits = true))
    release!(cache)
    return out
end

# KL(p || q) of the softmax of two columns, in Float64
function kl(a, b)
    ma = maximum(a)
    mb = maximum(b)
    za = sum(x -> exp(Float64(x - ma)), a)
    zb = sum(x -> exp(Float64(x - mb)), b)
    la = log(za) + ma
    lb = log(zb) + mb
    s  = 0.0
    for i in eachindex(a)
        p  = exp(Float64(a[i]) - la)
        s += p * ((Float64(a[i]) - la) - (Float64(b[i]) - lb))
    end
    return s
end

struct Quality
    positions :: Int
    same      :: Int
    mean_kl   :: Float64
    max_kl    :: Float64
    max_diff  :: Float64          # to the recorded logits, NaN if none
end

function compare(prompts, reference, got)
    n, same, total, worst, diff = 0, 0, 0.0, 0.0, NaN
    for (p, r, g) in zip(prompts, reference, got)
        for t in axes(r, 2)
            n    += 1
            same += argmax(view(r, :, t)) == argmax(view(g, :, t))
            k     = kl(view(r, :, t), view(g, :, t))
            total += k
            worst  = max(worst, k)
        end
        if p.want !== nothing
            d    = maximum(abs, g[p.index, :] - p.want)
            diff = isnan(diff) ? d : max(diff, d)
        end
    end
    return Quality(n, same, total / n, worst, diff)
end

function quality_line(label, q::Quality)
    println(
        rpad(label, 22), " positions ", q.positions, "  same top ",
        round(100q.same / q.positions; digits = 2), " %  mean KL ",
        round(q.mean_kl; sigdigits = 3), "  max KL ",
        round(q.max_kl; sigdigits = 3), "  max diff vs transformers ",
        isnan(q.max_diff) ? "-" : round(q.max_diff; sigdigits = 3)
    )
end

# ---- speed -----------------------------------------------------------------

function speed(label, model, tok, long)
    story  = "The quick brown fox jumps over the lazy dog near the river bank. "
    base   = encode(tok, "Write a long story about a fox. " * story^12)
    prompt = base[1:200]
    greedy = SamplingParams(temperature = 0.0)
    runs   = parse(Int, option("--runs", "3"))

    ctx = Context(model; capacity = 256)
    generate(ctx, tok, prompt; max_tokens = 8, sampling = greedy)
    release!(ctx)
    Metal.synchronize()

    best = 0.0
    for _ in 1:runs
        ctx  = Context(model; capacity = 512)
        r    = generate(ctx, tok, prompt; max_tokens = 256, sampling = greedy)
        best = max(best, length(r.tokens) / r.decode_seconds)
        release!(ctx)
    end
    println(
        rpad(label, 22), " decode ", round(best; digits = 1),
        " tok/s after 200 tokens; ", uptime()
    )

    two = Int32[base[1 + mod(i, length(base))] for i in 0:1999]
    pre = 0.0
    for _ in 1:runs
        ctx = Context(model; capacity = 2560)
        t   = @elapsed (prefill!(ctx, two); Metal.synchronize())
        pre = max(pre, 2000 / t)
        release!(ctx)
    end
    println(
        rpad(label, 22), " prefill ", round(pre; digits = 0),
        " tok/s (2000 tokens); allocated ", gib(allocated()),
        " GiB; ", uptime()
    )

    far    = Int32[base[1 + mod(i, length(base))] for i in 0:long - 1]
    best   = 0.0
    for _ in 1:runs
        ctx  = Context(model; capacity = long + 256)
        r    = generate(ctx, tok, far; max_tokens = 64, sampling = greedy)
        best = max(best, length(r.tokens) / r.decode_seconds)
        release!(ctx)
    end
    println(
        rpad(label, 22), " decode ", round(best; digits = 1),
        " tok/s after ", long, " tokens; allocated ", gib(allocated()),
        " GiB; ", uptime()
    )
    return nothing
end

# ---- main ------------------------------------------------------------------

function weights_bytes(dir)
    return sum(
        filesize(joinpath(dir, f)) for f in readdir(dir)
        if endswith(f, ".safetensors")
    )
end

function main()
    args   = filter(a -> !startswith(a, "--"), ARGS)
    flags  = Set(i for i in eachindex(ARGS) if startswith(ARGS[i], "--"))
    values = Set(i + 1 for i in flags)
    args   = [ARGS[i] for i in eachindex(ARGS) if !(i in flags || i in values)]
    name   = args[1]
    bits   = isempty(args[2:end]) ? [4, 8] : parse.(Int, args[2:end])
    ranges = Symbol.(split(option("--ranges", "search,minmax"), ","))
    only   = option("--only", "both")
    long   = parse(Int, option("--long", "6000"))
    total  = parse(Int, option("--positions", "2048"))
    keep   = option("--dir", nothing)
    work   = keep === nothing ? mktempdir() : mkpath(keep)
    src    = model_dir(name)
    src === nothing && error("model $name is not in the cache")
    tok    = load_tokenizer(src)
    println(
        "Metal.jl ", pkgversion(Metal), ", threads ", Threads.nthreads(),
        ", ", name, "; ", uptime()
    )

    variants = [(b, r) for b in bits for r in ranges]
    dirs     = Dict{Any, String}()
    for (b, r) in variants
        dest = joinpath(work, "$(basename(name))-q$b-$r")
        if !isfile(joinpath(dest, "model.safetensors"))
            t = @elapsed quantize_model(src; bits = b, range = r, dest)
            println(
                "quantized ", b, " bits, ", r, ": ", round(t; digits = 1),
                " s, ", gib(weights_bytes(dest)), " GiB"
            )
        end
        dirs[(b, r)] = dest
    end
    println("16-bit weights: ", gib(weights_bytes(src)), " GiB")

    if only != "speed"
        prompts = text_pieces(tok, total)
        occursin("Qwen3-0.6B", name) && append!(prompts, fixture_prompts(tok))
        model = load_model(src; device = :metal)
        reference = [logits_of(model, p.ids) for p in prompts]
        quality_line("16-bit", compare(prompts, reference, reference))
        model = nothing
        GC.gc()
        Metal.synchronize()
        for (b, r) in variants
            qm  = load_model(dirs[(b, r)]; device = :metal)
            got = [logits_of(qm, p.ids) for p in prompts]
            quality_line("$b bits, $r", compare(prompts, reference, got))
            qm  = nothing
            GC.gc()
            Metal.synchronize()
        end
    end

    if only != "quality"
        t0    = time()
        model = load_model(src; device = :metal)
        load  = time() - t0
        println("16-bit load ", round(load; digits = 1), " s; allocated ",
            gib(allocated()), " GiB; ", uptime())
        speed("16-bit", model, tok, long)
        model = nothing
        GC.gc()
        Metal.synchronize()
        for (b, r) in variants
            r == first(ranges) || continue
            t0 = time()
            qm = load_model(dirs[(b, r)]; device = :metal)
            load = time() - t0
            println(
                "$b bits load ", round(load; digits = 1), " s; allocated ",
                gib(allocated()), " GiB (file ",
                gib(weights_bytes(dirs[(b, r)])), " GiB); ", uptime()
            )
            speed("$b bits", qm, tok, long)
            qm = nothing
            GC.gc()
            Metal.synchronize()
        end
    end
    keep === nothing && rm(work; recursive = true)
    return nothing
end

main()
