# Where a prefill chunk of a quantized model goes: the expansion of each
# matrix to Float16, the library product on the expanded matrix, and both
# as `linear` does them; beside the product on the 16-bit weights
# (docs/measurements.md, section 10).
#
#     julia -t 10 --project=bench bench/quant_prefill.jl MODEL QDIR [T]
#
# MODEL is the 16-bit model (a name in the cache or a directory), QDIR the
# directory of its quantized form, T the tokens of the chunk (512, as
# `prefill!` cuts a prompt). The times are the best of three, summed over
# the layers. Needs Metal.jl 1.13.

using Metal
using lLLM
using LinearAlgebra: mul!

const EXT   = Base.get_extension(lLLM, :lLLMMetalExt)
const NAMES = (:q, :k, :v, :o, :gate, :up, :down)

load1() = split(strip(read(`uptime`, String)), "averages: ")[2]
ms(t)   = round(1000t; digits = 1)

function timed(f, layers, name, x)
    best = Inf
    for _ in 1:3
        Metal.synchronize()
        t = @elapsed begin
            for l in layers
                f(getfield(l, name), x)
            end
            Metal.synchronize()
        end
        best = min(best, t)
    end
    return best
end

input(n, T) = MtlMatrix{Float32, Metal.PrivateStorage}(
    randn(Float32, n, T) .* 0.1f0
)

function linear_free(W, x)
    y = lLLM.linear(W, x)
    Metal.unsafe_free!(y)
end

# the scratch holds some matrix of this size already
function product_only(Q, x)
    n = Q.in * size(Q, 2)
    W = reshape(view(EXT.scratch(n), 1:n), Q.in, size(Q, 2))
    y = EXT.alloc(size(Q, 2), size(x, 2))
    mul!(y, W', x)
    Metal.unsafe_free!(y)
end

function chunk_time(model, T)
    ids  = Int32.(rand(1000:20000, T))
    best = Inf
    for _ in 1:3
        cache = KVCache(model; capacity = T + 8)
        Metal.synchronize()
        t = @elapsed begin
            lLLM._free!(forward!(model, cache, ids))
            Metal.synchronize()
        end
        release!(cache)
        best = min(best, t)
    end
    return best
end

function quantized(qdir, T)
    q = load_model(qdir; device = :metal)
    println("quantized, whole chunk: ", ms(chunk_time(q, T)), " ms")
    totals = zeros(3)
    for n in NAMES
        Q = getfield(q.layers[1], n)
        x = input(Q.in, T)
        e = timed((M, _) -> EXT.expand(M), q.layers, n, x)
        p = timed(product_only, q.layers, n, x)
        l = timed(linear_free, q.layers, n, x)
        weights = Q.in * size(Q, 2) * length(q.layers)
        println(
            rpad(n, 5), " ", Q.in, " x ", size(Q, 2), ": expand ", ms(e),
            " ms (", round(weights / e / 1e9; digits = 1),
            " Gweights/s); product ", ms(p), "; linear ", ms(l)
        )
        totals .+= (e, p, l)
        Metal.unsafe_free!(x)
    end
    println(
        "all layers: expand ", ms(totals[1]), " ms, product ",
        ms(totals[2]), ", linear ", ms(totals[3]), "; load ", load1()
    )
    return nothing
end

function sixteen(name, T)
    m = load_model(isdir(name) ? name : model_dir(name); device = :metal)
    println("16-bit, whole chunk: ", ms(chunk_time(m, T)), " ms")
    total = 0.0
    for n in NAMES
        x = input(size(getfield(m.layers[1], n), 1), T)
        l = timed(linear_free, m.layers, n, x)
        println(rpad(n, 5), " linear ", ms(l), " ms")
        total += l
        Metal.unsafe_free!(x)
    end
    println("all layers: linear ", ms(total), " ms; load ", load1())
    return nothing
end

function main(name, qdir, T)
    println("Metal.jl ", pkgversion(Metal), "; T = ", T, "; load ", load1())
    quantized(qdir, T)
    EXT.release_scratch!()
    GC.gc()
    sixteen(name, T)
    return nothing
end

if length(ARGS) < 2
    println(stderr, "usage: quant_prefill.jl MODEL QDIR [T]")
    exit(2)
end
main(ARGS[1], ARGS[2], length(ARGS) > 2 ? parse(Int, ARGS[3]) : 512)
