# Quantized weights against 16-bit: quality and speed (docs/measurements.md,
# section 10).
#
#     julia -t 10 --project=bench bench/quant.jl MODEL [BITS ...]
#         [--dir DIR] [--ranges search,minmax] [--positions 2048]
#         [--only quality|speed] [--runs 3] [--long 6000]
#
# MODEL is a name in the cache (`Qwen/Qwen3-0.6B`), BITS are 4, 5, 6 and 8 (all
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
    base   = encode(tok, "Write a long story about a fox. " * story^60)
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

# ---- simulated schemes -----------------------------------------------------
#
# Quantize each matrix and expand it again, write the result as an ordinary
# Float16 model and run that through the 16-bit path. Codes of any width
# from 2 to 8 and any group size, scale and offset in Float16 (`pbits` 16)
# or in 8 bits relative to the largest scale and the offset range of the
# output (`pbits` 8). Nothing is packed, so this measures the scheme only.

fixed(b) = _ -> b

const ROWS = Dict(
    "4-64"  => (bits = fixed(4), group = 64, pbits = 16),
    "4-32"  => (bits = fixed(4), group = 32, pbits = 16),
    "4-16"  => (bits = fixed(4), group = 16, pbits = 16),
    "5-64"  => (bits = fixed(5), group = 64, pbits = 16),
    "5-32"  => (bits = fixed(5), group = 32, pbits = 16),
    "6-64"  => (bits = fixed(6), group = 64, pbits = 16),
    "6-32"  => (bits = fixed(6), group = 32, pbits = 16),
    "8-64"  => (bits = fixed(8), group = 64, pbits = 16),
    "m6-4"  => (
        bits = c -> c == :mlp ? 6 : 4, group = 64, pbits = 16
    ),
    "m8-5"  => (
        bits = c -> c == :mlp ? 8 : 5, group = 64, pbits = 16
    ),
    "4-16p" => (bits = fixed(4), group = 16, pbits = 8),
    "4-32p" => (bits = fixed(4), group = 32, pbits = 8),
)

function simulate(x, bits, group, pbits)
    nin, nout = size(x)
    levels = Float32((1 << bits) - 1)
    ng     = nin ÷ group
    out    = Matrix{Float16}(undef, nin, nout)
    Threads.@threads for j in 1:nout
        c  = Vector{UInt8}(undef, group)
        c2 = Vector{UInt8}(undef, group)
        sc = Vector{Float32}(undef, ng)
        of = Vector{Float32}(undef, ng)
        for k in 1:ng
            r = (k - 1) * group + 1:k * group
            p = lLLM._group!(c, c2, view(x, r, j), Int(levels), true)
            sc[k], of[k] = lLLM._scale_offset(p)
            if pbits == 16
                for i in 1:group
                    out[r[i], j] = Float16(sc[k] * Float32(c[i]) + of[k])
                end
            end
        end
        if pbits != 16
            step_s = maximum(abs, sc) / 255
            lo, hi = extrema(of)
            step_o = (hi - lo) / 255
            for k in 1:ng
                s   = step_s == 0 ? 0f0 : step_s * round(sc[k] / step_s)
                o   = step_o == 0 ? lo : lo + step_o * round((of[k] - lo) / step_o)
                inv = s == 0 ? 0f0 : 1f0 / s
                for i in (k - 1) * group + 1:k * group
                    code = clamp(round((x[i, j] - o) * inv), 0f0, levels)
                    out[i, j] = Float16(s * code + o)
                end
            end
        end
    end
    return out
end

# Returns the bits a weight, as code bits plus parameters and as packed
# into 32-bit words, over the matrices.
function write_simulated(src, dest, row)
    w     = open_weights(src)
    cfg   = load_config(src)
    names = sort!(collect(keys(w)))
    cfg.tie_embeddings && filter!(!=("lm_head.weight"), names)
    specs = Tuple[]
    for name in names
        shape = w[name].shape
        if length(shape) == 1
            push!(specs, (name, "F32", (shape[1],), 4 * shape[1]))
        else
            push!(specs, (
                name, "F16", (shape[2], shape[1]), 2 * shape[1] * shape[2]
            ))
        end
    end
    header  = lLLM._header_bytes(Dict{String, String}(), specs)
    nominal = 0.0
    packed  = 0.0
    count   = 0
    mkpath(dest)
    open(joinpath(dest, "model.safetensors"), "w") do io
        write(io, htol(UInt64(length(header))))
        write(io, header)
        for name in names
            x = tensor(w, name, Float32)
            if ndims(x) == 1
                write(io, x)
                continue
            end
            b = row.bits(lLLM._class(name))
            n = length(x)
            nominal += n * (b + row.pbits / row.group * 2)
            packed  += n * (32 / (32 ÷ b) + row.pbits / row.group * 2)
            count   += n
            write(io, simulate(x, b, row.group, row.pbits))
        end
    end
    cp(joinpath(src, "config.json"), joinpath(dest, "config.json"))
    return nominal / count, packed / count
end

function simulated(src, prompts, reference, keys_, work)
    for key in keys_
        row  = ROWS[key]
        dest = joinpath(work, "sim-" * key)
        t0   = time()
        nominal, packed = write_simulated(src, dest, row)
        t1   = time() - t0
        qm   = load_model(dest; device = :metal)
        got  = [logits_of(qm, p.ids) for p in prompts]
        q    = compare(prompts, reference, got)
        println(
            rpad(key, 7), " bits a weight ", round(nominal; digits = 2),
            " (packed ", round(packed; digits = 2), ")  same top ",
            round(100q.same / q.positions; digits = 2), " %  mean KL ",
            round(q.mean_kl; sigdigits = 3), "  max KL ",
            round(q.max_kl; sigdigits = 3), "  max diff vs transformers ",
            isnan(q.max_diff) ? "-" : round(q.max_diff; sigdigits = 3),
            "  (", round(t1; digits = 0), " s to write); ", uptime()
        )
        qm = nothing
        GC.gc()
        Metal.synchronize()
        rm(dest; recursive = true)
    end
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
    bits   = isempty(args[2:end]) ? [4, 5, 6, 8] : parse.(Int, args[2:end])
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

    sim = option("--sim", nothing)
    if sim !== nothing
        prompts = text_pieces(tok, total)
        occursin("Qwen3-0.6B", name) && append!(prompts, fixture_prompts(tok))
        model = load_model(src; device = :metal)
        reference = [logits_of(model, p.ids) for p in prompts]
        model = nothing
        GC.gc()
        Metal.synchronize()
        simulated(src, prompts, reference, split(sim, ","), work)
        keep === nothing && rm(work; recursive = true)
        return nothing
    end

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

        # where the loss of 4 bits comes from: one class at 8 bits, and
        # groups of 32
        if option("--parts", "no") == "yes"
            parts = [
                ("4 bits, embed 8",     (classes = (embed = 8,),)),
                ("4 bits, attention 8", (classes = (attention = 8,),)),
                ("4 bits, mlp 8",       (classes = (mlp = 8,),)),
                ("4 bits, group 32",    (group = 32,)),
            ]
            for (label, kw) in parts
                dest = joinpath(work, "$(basename(name))-" * replace(label, r"[ ,]+" => "-"))
                isfile(joinpath(dest, "model.safetensors")) ||
                    quantize_model(src; bits = 4, range = :search, dest, kw...)
                qm  = load_model(dest; device = :metal)
                got = [logits_of(qm, p.ids) for p in prompts]
                quality_line(label, compare(prompts, reference, got))
                println("  file ", weights_bytes(dest) ÷ 2^20, " MiB")
                qm  = nothing
                GC.gc()
                Metal.synchronize()
            end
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
