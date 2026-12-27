# The product of a quantized matrix with one vector, alone: weights a second
# and packed GB a second for each width (docs/measurements.md, sections 1
# and 10).
#
#     julia -t 10 --project=bench bench/quant_kernel.jl [--bits 4,5,6,8]
#         [--in 2560] [--out 9728] [--copies 16] [--tune] [--runs 3]
#
# The matrix has the size of an MLP matrix of Qwen3-4B. `--copies` different
# arrays are used in turn, so that the weights do not stay in the cache.
# `--tune` also tries other sizes of work for a lane, a simdgroup and a
# threadgroup, and prints the five best. Needs Metal.jl 1.13.

using Metal
using lLLM
using Random

const EXT = Base.get_extension(lLLM, :lLLMMetalExt)

function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

uptime() = strip(read(`uptime`, String))

# The compiled kernel is called directly: `launch` looks it up for each call,
# which costs about as much as the kernel runs on a matrix this size.
function rate(x, xs, y, tune, copies, runs)
    Q    = copies[1]
    uw   = EXT.unit_words(Q.bits)
    upg  = Q.group ÷ EXT.unit_codes(Q.bits)
    vals = (
        Val(Q.bits), Val(uw), Val(upg), Val(tune.nu), Val(tune.c), Val(tune.s)
    )
    kernel = Metal.@metal launch = false EXT.qgemv_kernel!(
        y, Q.codes, Q.params, x, xs, vals...
    )
    threads = 32tune.s
    groups  = cld(size(Q, 2), tune.s * tune.c)
    reps    = 20 * length(copies)
    best    = Inf
    for _ in 1:runs
        Metal.synchronize()
        t = @elapsed begin
            for r in 1:reps
                P = copies[mod1(r, length(copies))]
                kernel(
                    y, P.codes, P.params, x, xs, vals...; threads, groups
                )
            end
            Metal.synchronize()
        end
        best = min(best, t / reps)
    end
    return best
end

function main()
    nin    = parse(Int, option("--in", "2560"))
    nout   = parse(Int, option("--out", "9728"))
    copies = parse(Int, option("--copies", "16"))
    runs   = parse(Int, option("--runs", "3"))
    widths = parse.(Int, split(option("--bits", "4,5,6,8"), ","))
    tune   = "--tune" in ARGS
    println(
        "Metal.jl ", pkgversion(Metal), ", matrix ", nin, " x ", nout, ", ",
        copies, " copies; ", uptime()
    )
    W = randn(Xoshiro(1), Float32, nin, nout) .* 0.05f0
    x = MtlVector{Float32, Metal.PrivateStorage}(randn(Xoshiro(2), Float32, nin))
    y = MtlVector{Float32, Metal.PrivateStorage}(undef, nout)
    for bits in widths
        q = lLLM.quantize_matrix(W; bits, group = 64, range = :minmax)
        Qs = [EXT.upload(q) for _ in 1:copies]
        xs = EXT.group_sums(Qs[1], x)
        bytes = 4 * (length(q.codes) + length(q.params))
        variants = tune ?
            [
                (nu = a, c = b, s = c) for a in (1, 2, 4), b in (1, 2, 4),
                c in (2, 4, 8)
            ] :
            [EXT.Q_TUNE[bits]]
        results = []
        for v in variants
            t = rate(x, xs, y, v, Qs, runs)
            push!(results, (t, v))
        end
        sort!(results; by = first)
        for (t, v) in results[1:min(end, tune ? 5 : 1)]
            println(
                bits, " bits ", v, ": ", round(nin * nout / t / 1e9; digits = 0),
                " Gweights/s, ", round(bytes / t / 1e9; digits = 0),
                " GB/s packed, ", round(t * 1e6; digits = 0), " us; ",
                uptime()
            )
        end
        if tune
            t = rate(x, xs, y, EXT.Q_TUNE[bits], Qs, runs)
            println(
                bits, " bits now ", EXT.Q_TUNE[bits], ": ",
                round(nin * nout / t / 1e9; digits = 0), " Gweights/s"
            )
        end
        foreach(Metal.unsafe_free!, [Q.codes for Q in Qs])
    end
    return nothing
end

main()
