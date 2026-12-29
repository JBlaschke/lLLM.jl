# Quantized models on the GPU against the CPU, on the tiny random Qwen3 of
# the fixtures and on matrices (docs/architecture.md, section 20).
#
# One column is computed on the packed words and equals the CPU, which
# expands the weights to Float32. Several columns expand the matrix to
# Float16 and use the library product: they equal a CPU model whose
# weights are rounded to Float16, as in test_metal_model.jl.

using JSON, Random

Metal.allowscalar(false)

const EXT    = Base.get_extension(lLLM, :lLLMMetalExt)
const TINY   = joinpath(FIXTURES, "tiny-qwen3")
const CASES  = JSON.parsefile(joinpath(FIXTURES, "model_cases_tiny.json"))
tokens(case) = Int32.(case["tokens"])
maxdiff(a, b) = maximum(abs, Array(a) - b)

rounded(x) = Float32.(Float16.(x))

# groups that fill whole words at each width
const QGROUPS = Dict(
    4 => (8, 16, 64), 5 => (32, 64), 6 => (16, 48, 64), 8 => (4, 8, 64)
)

# The matrices of the layers are rounded. The embedding is not (it is read
# in Float32), and the head is rounded only for a product on several
# columns (`head = true`).
function rounded_model(m; head = true)
    layers = [
        LayerWeights(
            L.attn_norm, rounded(L.q), rounded(L.k), rounded(L.v),
            rounded(L.o), L.q_norm, L.k_norm, L.mlp_norm,
            rounded(L.gate), rounded(L.up), rounded(L.down)
        ) for L in m.layers
    ]
    return Model(
        m.config, m.embed, layers, m.final_norm,
        head ? rounded(m.head) : m.head, m.rope
    )
end

@testset "matrices: one column and several, both widths" begin
    rng = Xoshiro(7)
    # outputs not a multiple of 8, inputs that leave lanes idle
    for bits in (4, 5, 6, 8), group in QGROUPS[bits], (nin, nout) in (
                (128, 37), (192, 1), (64, 9), (1024, 130)
            )
        nin % group == 0 || continue
        W  = randn(rng, Float32, nin, nout) .* 0.05f0
        q  = lLLM.quantize_matrix(W; bits, group)
        D  = lLLM.dequantize(q)
        g  = EXT.upload(q)
        x  = randn(rng, Float32, nin)
        X  = randn(rng, Float32, nin, 5)
        xd = MtlVector{Float32, Metal.PrivateStorage}(x)
        Xd = MtlMatrix{Float32, Metal.PrivateStorage}(X)
        @test maxdiff(linear(g, xd), D' * x) < 2e-4
        @test maxdiff(linear(g, Xd[:, 1:1]), D' * X[:, 1:1]) < 2e-4
        # several columns go through Float16
        @test maxdiff(linear(g, Xd), rounded(D)' * X) < 5e-3
        @test g.in == nin && size(g) == (nin, nout)
        # every weight at its place, to the rounding of Float16
        E = Array(EXT.expand(g))
        @test eltype(E) == Float16 && size(E) == (nin, nout)
        @test maximum(abs, Float32.(E) - D) < 2f-4
    end
end

@testset "matrices that read the same column" begin
    rng = Xoshiro(8)
    W   = randn(rng, Float32, 128, 11) .* 0.05f0
    x   = randn(rng, Float32, 128, 1)
    xd  = MtlMatrix{Float32, Metal.PrivateStorage}(x)
    qs  = [lLLM.quantize_matrix(W; bits, group = 64) for bits in (4, 5, 6, 8)]
    gs  = map(EXT.upload, qs)
    # the sums of x over a group are shared only between equal widths
    for set in ((1, 1, 1), (2, 2), (1, 2, 3, 4), (4, 1), (3, 3, 2))
        ys = lLLM.linears(xd, gs[collect(set)]...)
        @test length(ys) == length(set)
        for (y, k) in zip(ys, set)
            @test maxdiff(y, lLLM.dequantize(qs[k])' * x) < 2e-4
        end
    end
end

# a quantized copy of the tiny model; `group` 32 fits all its matrices
function quantized_dir(f, bits)
    mktempdir() do dir
        quantize_model(TINY; dest = dir, group = 32, bits)
        f(dir)
    end
end

for bits in (4, 5, 6, 8)
    quantized_dir(bits) do dir
        cpu  = load_model(dir)
        near = rounded_model(cpu)
        last_near = rounded_model(cpu; head = false)
        gpu  = load_model(dir; device = :metal)

        @testset "$bits bits: load_model keeps the weights packed" begin
            @test gpu.embed isa QuantizedMatrix
            @test gpu.embed.codes isa MtlMatrix{UInt32}
            @test gpu.head === gpu.embed
            @test gpu.embed.bits == bits && gpu.embed.group == 32
            @test size(gpu.layers[1].q) == (64, 96)
            @test size(gpu.layers[2].down) == (32, 64)
            @test gpu.layers[1].attn_norm isa MtlVector{Float32}
            @test KVCache(gpu; capacity = 8).k[1] isa MtlArray{Float32, 3}
        end

        @testset "$bits bits: logits are those of the CPU" begin
            for case in CASES
                ids  = tokens(case)
                want = forward!(cpu, KVCache(cpu), ids; all_logits = true)
                # one token is on the packed words: no Float16 anywhere
                one = length(ids) == 1
                m1  = one ? cpu : near
                m2  = one ? cpu : last_near
                near_want = forward!(m1, KVCache(m1), ids; all_logits = true)
                got  = forward!(gpu, KVCache(gpu), ids; all_logits = true)
                @test size(got) == size(want)
                @test got isa MtlArray{Float32}
                # a chunk is expanded to Float16
                @test maxdiff(got, near_want) < 1e-3
                last = forward!(gpu, KVCache(gpu), ids)
                @test size(last) == (256,)
                @test maxdiff(
                    last, forward!(m2, KVCache(m2), ids)
                ) < 1e-3
                # one token at a time is on the packed words, exactly the CPU
                cache = KVCache(gpu)
                each  = reduce(hcat, [
                    Array(forward!(gpu, cache, ids[t:t]))
                    for t in 1:min(length(ids), 12)
                ])
                @test maximum(abs, each - want[:, 1:size(each, 2)]) < 1e-3
            end
        end

        @testset "$bits bits: chunking and the cache" begin
            ids  = tokens(CASES[end])
            near_want = forward!(near, KVCache(near), ids; all_logits = true)
            cache = KVCache(gpu; capacity = 4)
            parts = Matrix{Float32}[]
            pos   = 0
            for s in (2, 3, 5, 8, 13, 33)
                push!(parts, Array(forward!(
                    gpu, cache, ids[pos + 1:pos + s]; all_logits = true
                )))
                pos += s
            end
            @test length(cache) == length(ids)
            got = reduce(hcat, parts)
            @test maximum(abs, got - near_want) < 1e-3
        end

        @testset "$bits bits: forward! leaves no temporaries" begin
            allocated() = Int(Metal.device().currentAllocatedSize)
            ids   = tokens(CASES[end])[1:30]
            cache = KVCache(gpu; capacity = 64)
            forward!(gpu, cache, ids)
            forward!(gpu, cache, ids[1:1])
            forward!(gpu, cache, ids[1:3]; all_logits = true)
            truncate!(cache, 0)
            Metal.synchronize()
            GC.gc()
            before = allocated()
            scratch = EXT.scratch_bytes()
            @test scratch > 0
            GC.enable(false)
            try
                for _ in 1:5
                    truncate!(cache, 0)
                    lLLM._host(forward!(gpu, cache, ids))
                    lLLM._host(forward!(gpu, cache, ids[1:1]))
                    lLLM._host(forward!(gpu, cache, ids[1:3]; all_logits = true))
                end
                Metal.synchronize()
                @test allocated() - before < 100_000
                # the scratch is the largest matrix and does not grow
                @test EXT.scratch_bytes() == scratch
            finally
                GC.enable(true)
            end
            release!(cache)
        end
    end
end

@testset "the scratch is as large as the largest matrix, and can go" begin
    quantized_dir(4) do dir
        gpu = load_model(dir; device = :metal)
        EXT.release_scratch!()
        @test EXT.scratch_bytes() == 0
        forward!(gpu, KVCache(gpu), tokens(CASES[end])[1:4])
        # the largest matrix the layers use: 64 x 96 (q), or the head if all
        # logits are asked for
        @test EXT.scratch_bytes() == 2 * 64 * 96
        forward!(gpu, KVCache(gpu), tokens(CASES[end])[1:4]; all_logits = true)
        @test EXT.scratch_bytes() == 2 * 64 * 256
        EXT.release_scratch!()
        @test EXT.scratch_bytes() == 0
    end
end

@testset "a quantized model through lllm serve's loader" begin
    quantized_dir(4) do dir
        gpu = load_model(dir; device = :metal)
        @test gpu isa Model
        @test_throws ArgumentError load_model(dir; device = :tpu)
    end
end
