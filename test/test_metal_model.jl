# The model on the GPU against the reference model on the CPU, on the tiny
# random Qwen3 of the fixtures (docs/architecture.md, sections 13 and 15).
# The CPU model gets the weights rounded to Float16, as the GPU model does.

using JSON

Metal.allowscalar(false)

dir   = joinpath(FIXTURES, "tiny-qwen3")
cases = JSON.parsefile(joinpath(FIXTURES, "model_cases_tiny.json"))
tokens(case) = Int32.(case["tokens"])
maxdiff(a, b) = maximum(abs, Array(a) - b)

rounded(x) = Float32.(Float16.(x))

function rounded_model(m)
    layers = [
        LayerWeights(
            L.attn_norm, rounded(L.q), rounded(L.k), rounded(L.v),
            rounded(L.o), L.q_norm, L.k_norm, L.mlp_norm,
            rounded(L.gate), rounded(L.up), rounded(L.down)
        ) for L in m.layers
    ]
    embed = rounded(m.embed)
    return Model(m.config, embed, layers, m.final_norm, embed, m.rope)
end

cpu = rounded_model(load_model(dir))
gpu = load_model(dir; device = :metal)

@testset "load_model on the GPU" begin
    @test string(gpu.config) == string(cpu.config)
    @test gpu.embed isa MtlMatrix{Float16}
    @test gpu.head === gpu.embed
    @test gpu.rope.cos isa MtlMatrix{Float32}
    @test gpu.layers[1].attn_norm isa MtlVector{Float32}
    @test size(gpu.layers[1].q) == (64, 96)
    @test Array(gpu.rope.cos) == cpu.rope.cos

    cache = KVCache(gpu; capacity = 8)
    @test eltype(cache.k[1]) == Float32
    @test cache.k[1] isa MtlArray
    @test size(cache.k[2]) == (24, 2, 8)
    @test_throws ArgumentError load_model(dir; device = :tpu)
end

# a safetensors file with bfloat16 matrices (write_safetensors cannot)
function write_bf16_model(path, w)
    bits(x) = UInt16.(reinterpret.(UInt32, x) .>> 16)
    names   = sort!(collect(keys(w)))
    header  = String[]
    blobs   = Vector{UInt8}[]
    pos     = 0
    for name in names
        x     = tensor(w, name, Float32)
        data  = ndims(x) == 1 ? x : bits(x)
        dtype = ndims(x) == 1 ? "F32" : "BF16"
        bytes = collect(reinterpret(UInt8, vec(data)))
        shape = join(reverse(size(x)), ",")
        push!(
            header,
            "\"$name\":{\"dtype\":\"$dtype\",\"shape\":[$shape]," *
            "\"data_offsets\":[$pos,$(pos + length(bytes))]}"
        )
        push!(blobs, bytes)
        pos += length(bytes)
    end
    json = "{" * join(header, ",") * "}"
    json *= " "^mod(-ncodeunits(json), 8)
    open(path, "w") do io
        write(io, htol(UInt64(ncodeunits(json))))
        write(io, json)
        foreach(b -> write(io, b), blobs)
    end
end

@testset "bfloat16 and float16 files" begin
    w = open_safetensors(joinpath(dir, "model.safetensors"))
    from(b) = reinterpret.(Float32, UInt32.(b) .<< 16)
    bf(x)   = from(UInt16.(reinterpret.(UInt32, x) .>> 16))
    mktempdir() do tmp
        cp(joinpath(dir, "config.json"), joinpath(tmp, "config.json"))
        write_bf16_model(joinpath(tmp, "model.safetensors"), w)
        g = load_model(tmp; device = :metal)
        @test g.embed isa MtlMatrix{Core.BFloat16}
        c = load_model(tmp)                      # the CPU reads bfloat16 too
        ids = tokens(cases[end])
        got  = forward!(g, KVCache(g), ids; all_logits = true)
        want = forward!(c, KVCache(c), ids; all_logits = true)
        @test maxdiff(got, want) < 1e-3
    end
    mktempdir() do tmp
        cp(joinpath(dir, "config.json"), joinpath(tmp, "config.json"))
        tensors = Pair{String, Any}[
            name => (
                ndims(tensor(w, name, Float32)) == 1 ?
                tensor(w, name, Float32) : Float16.(tensor(w, name, Float32))
            ) for name in sort!(collect(keys(w)))
        ]
        write_safetensors(joinpath(tmp, "model.safetensors"), tensors)
        g = load_model(tmp; device = :metal)
        @test g.embed isa MtlMatrix{Float16}
        ids = tokens(cases[end])
        got  = forward!(g, KVCache(g), ids)
        want = forward!(cpu, KVCache(cpu), ids)
        @test maxdiff(got, want) < 1e-3

        # 6 bytes in front put every matrix at 2 modulo 4 in the file,
        # where the kernels cannot read it as 32-bit words: it is copied
        shifted = joinpath(tmp, "shifted")
        mkdir(shifted)
        cp(joinpath(dir, "config.json"), joinpath(shifted, "config.json"))
        write_safetensors(
            joinpath(shifted, "model.safetensors"),
            Pair{String, Any}["0.pad" => Float16[1, 2, 3], tensors...]
        )
        moved = open_weights(shifted)
        @test moved["model.embed_tokens.weight"].offset % 4 == 2
        g = load_model(shifted; device = :metal)
        @test g.embed isa MtlMatrix{Float16}
        @test maxdiff(forward!(g, KVCache(g), ids), want) < 1e-3
        @test maxdiff(
            forward!(g, KVCache(g), ids; all_logits = true),
            forward!(cpu, KVCache(cpu), ids; all_logits = true)
        ) < 1e-3
    end
end

@testset "logits are those of the CPU with the same weights" begin
    for case in cases
        ids  = tokens(case)
        want = forward!(cpu, KVCache(cpu), ids; all_logits = true)
        got  = forward!(gpu, KVCache(gpu), ids; all_logits = true)
        @test size(got) == size(want)
        @test got isa MtlArray{Float32}
        @test maxdiff(got, want) < 1e-3
        last = forward!(gpu, KVCache(gpu), ids)
        @test size(last) == (256,)
        @test maxdiff(last, want[:, end]) < 1e-3
    end
end

@testset "chunking and the cache" begin
    ids  = tokens(cases[end])
    want = forward!(cpu, KVCache(cpu), ids; all_logits = true)
    T    = length(ids)

    cache = KVCache(gpu; capacity = 4)           # grows while running
    each  = reduce(
        hcat, [Array(forward!(gpu, cache, ids[t:t])) for t in 1:T]
    )
    @test length(cache) == T
    @test capacity(cache) >= T
    @test eltype(cache.k[1]) == Float32
    @test maximum(abs, each - want) < 1e-3

    for sizes in ([1, 2, 3, 5, 8, 13, 32], [63, 1], [10, 54], [1, 63])
        @test sum(sizes) == T
        cache = KVCache(gpu; capacity = 3)
        parts = Matrix{Float32}[]
        pos   = 0
        for s in sizes
            chunk = ids[pos + 1:pos + s]
            push!(parts, Array(forward!(gpu, cache, chunk; all_logits = true)))
            pos += s
        end
        @test length(cache) == T
        @test maximum(abs, reduce(hcat, parts) - want) < 1e-3
    end
end

@testset "truncate! then continue equals a fresh run" begin
    ids   = tokens(cases[end])
    fresh = forward!(cpu, KVCache(cpu), ids[1:30])

    cache = KVCache(gpu)
    forward!(gpu, cache, ids)
    truncate!(cache, 20)
    forward!(gpu, cache, Int32.(mod.(ids[21:30] .+ 7, 256)))
    truncate!(cache, 20)
    again = forward!(gpu, cache, ids[21:30])
    @test length(cache) == 30
    @test maxdiff(again, fresh) < 1e-3

    empty!(cache)
    @test maxdiff(forward!(gpu, cache, ids[1:30]), fresh) < 1e-3
end

@testset "reserve! keeps the keys and values" begin
    ids   = tokens(cases[end])
    cache = KVCache(gpu; capacity = 2)
    forward!(gpu, cache, ids[1:20])
    reserve!(cache, 300)
    @test capacity(cache) >= 300
    @test cache.k[1] isa MtlArray{Float32, 3}
    rest = forward!(gpu, cache, ids[21:40])
    want = forward!(cpu, KVCache(cpu), ids[1:40])
    @test maxdiff(rest, want) < 1e-3
end

# The collector does not see the size of GPU arrays: a dropped cache has
# to give its memory back itself.
@testset "release! and reserve! free GPU memory" begin
    allocated() = Int(Metal.device().currentAllocatedSize)
    ids   = tokens(cases[end])
    cache = KVCache(gpu; capacity = 256)
    forward!(gpu, cache, ids[1:20])
    Metal.synchronize()
    GC.gc()
    before = allocated()
    bytes(c) = sum(sizeof, c.k) + sum(sizeof, c.v)

    GC.enable(false)
    try
        small = bytes(cache)
        reserve!(cache, 512)
        Metal.synchronize()
        big = bytes(cache)
        @test big == 2small
        # the old arrays are gone: the total grew by their difference only
        @test allocated() - before < big - small ÷ 2
        rest = forward!(gpu, cache, ids[21:40])
        want = forward!(cpu, KVCache(cpu), ids[1:40])
        @test maxdiff(rest, want) < 1e-3

        Metal.synchronize()
        held = allocated()
        release!(cache)
        @test held - allocated() > big ÷ 2
        @test isempty(cache.k) && isempty(cache.v)
    finally
        GC.enable(true)
    end

    ctx = Context(gpu; capacity = 64)
    prefill!(ctx, ids[1:10])
    @test release!(ctx) === nothing
    @test isempty(ctx.tokens) && isempty(ctx.cache.k)
end

# A pass makes dozens of temporaries per layer, and every reshape of one
# holds its memory too; none may be left to the collector.
@testset "forward! leaves no temporaries on the GPU" begin
    allocated() = Int(Metal.device().currentAllocatedSize)
    ids   = tokens(cases[end])[1:30]
    cache = KVCache(gpu; capacity = 64)
    forward!(gpu, cache, ids)
    forward!(gpu, cache, ids[1:1])
    truncate!(cache, 0)
    Metal.synchronize()
    GC.gc()
    before = allocated()

    GC.enable(false)
    try
        for _ in 1:5
            truncate!(cache, 0)
            lg = forward!(gpu, cache, ids)
            lLLM._host(lg)
            lg = forward!(gpu, cache, ids[1:1])
            lLLM._host(lg)
            lg = forward!(gpu, cache, ids[1:3]; all_logits = true)
            lLLM._host(lg)
        end
        Metal.synchronize()
        # no pass has left anything behind: the pool of the allocator may
        # keep a few small buffers, a leak would be megabytes
        @test allocated() - before < 100_000
    finally
        GC.enable(true)
    end
    release!(cache)
end

@testset "limits and arguments" begin
    cache = KVCache(gpu; capacity = 8)
    forward!(gpu, cache, Int32[1, 2, 3])
    @test_throws ArgumentError forward!(gpu, cache, zeros(Int32, 510))
    @test length(cache) == 3
    @test_throws ArgumentError forward!(gpu, KVCache(gpu), Int32[])
    @test_throws ArgumentError forward!(gpu, KVCache(gpu), Int32[256])
    @test_throws ArgumentError forward!(gpu, KVCache(gpu), Int32[-1])
end

@testset "trace" begin
    names = String[]
    sizes = Tuple[]
    trace = (name, x) -> (push!(names, name); push!(sizes, size(x)))
    forward!(gpu, KVCache(gpu), Int32[5, 6, 7]; trace)
    @test names == ["embed", "layers.0", "layers.1"]
    @test all(==((64, 3)), sizes)
end
