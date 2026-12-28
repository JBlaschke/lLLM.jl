using Random

const TINY = joinpath(FIXTURES, "tiny-qwen3")
const TOKS = joinpath(FIXTURES, "tiny-tokenizer")

# the codes of a quantized matrix, read from the stream of bits of each
# column (section 20): code k at stream bits bits * k to bits * k + bits - 1
function unpack(q)
    out = zeros(Int, q.in, size(q, 2))
    for j in 1:size(q, 2)
        stream = [
            (w >> b) & 1 == 1 for w in q.codes[:, j] for b in 0:31
        ]
        for i in 1:q.in
            out[i, j] = sum(
                Int(stream[(i - 1) * q.bits + b + 1]) << b
                for b in 0:q.bits - 1
            )
        end
    end
    return out
end

# the words of codes written as one number, lowest code lowest
function words_of(codes, bits)
    total = sum(BigInt(c) << (bits * (k - 1)) for (k, c) in enumerate(codes))
    n     = cld(bits * length(codes), 32)
    return UInt32[(total >> (32 * (w - 1))) & 0xffffffff for w in 1:n]
end

# the groups that suit each width (group * bits a multiple of 32)
const GROUPS = Dict(
    4 => (8, 16, 32, 64), 5 => (32, 64, 96), 6 => (16, 32, 48, 64),
    8 => (4, 8, 32, 64)
)

# scale and offset of group k of column j, as Float32 of the Float16 values
function params(q, k, j)
    p = q.params[k, j]
    return (
        Float32(reinterpret(Float16, UInt16(p & 0xffff))),
        Float32(reinterpret(Float16, UInt16(p >> 16)))
    )
end

# How far a weight is off beyond what min/max allows: half a step, the
# rounding of the scale (up to `levels` steps at the top) and of the offset.
function excess(W, q, levels)
    worst = 0.0
    D     = lLLM.dequantize(q)
    for j in axes(W, 2), k in 1:q.in ÷ q.group
        r        = (k - 1) * q.group + 1:k * q.group
        lo, hi   = extrema(W[r, j])
        s16, o16 = params(q, k, j)
        bound    = s16 / 2 + levels * abs(s16 - (hi - lo) / levels) +
            abs(o16 - lo)
        slack    = 8 * eps(Float32) * (maximum(abs, W[r, j]) + levels * s16)
        for i in r
            worst = max(worst, abs(D[i, j] - W[i, j]) - bound - slack)
        end
    end
    return worst
end

group_error(W, D, k, j, g) =
    sum(abs2, W[(k - 1) * g + 1:k * g, j] - D[(k - 1) * g + 1:k * g, j])

@testset "words: the first code is in the lowest bits" begin
    W = reshape(Float32.(0:15), 16, 1)
    q = lLLM.quantize_matrix(W; bits = 4, group = 16, range = :minmax)
    @test q.codes == reshape(UInt32[0x76543210, 0xfedcba98], 2, 1)
    @test unpack(q) == reshape(0:15, 16, 1)
    @test params(q, 1, 1) == (1f0, 0f0)

    W = reshape(Float32[0, 255, 1, 254, 2, 253, 3, 252], 8, 1)
    q = lLLM.quantize_matrix(W; bits = 8, group = 8, range = :minmax)
    @test q.codes == reshape(UInt32[0xfe01ff00, 0xfc03fd02], 2, 1)
    @test lLLM.dequantize(q) == W
    @test size(q) == (8, 1)
    @test size(q, 1) == 8 && size(q, 2) == 1

    # 5 and 6 bits: a code crosses a word, the stream goes on in the next
    for (bits, group) in ((5, 32), (6, 16), (6, 32), (5, 64))
        codes = [(7k + 3) % 2^bits for k in 0:group - 1]
        codes[1] = 0
        codes[2] = 2^bits - 1
        W = reshape(Float32.(codes), group, 1)
        q = lLLM.quantize_matrix(W; bits, group, range = :minmax)
        @test vec(q.codes) == words_of(codes, bits)
        @test vec(unpack(q)) == codes
        @test lLLM.dequantize(q) == W
        @test size(q.codes) == (group * bits ÷ 32, 1)
    end
    W = reshape(Float32.(0:31), 32, 1)
    q = lLLM.quantize_matrix(W; bits = 5, group = 32, range = :minmax)
    # codes 0 to 5 fill 30 bits, code 6 (110) has its low two bits (10) in
    # the top of word 1 and its high bit in the bottom of word 2
    @test q.codes[1] >> 30 == 0b10
    @test q.codes[2] & 1 == 1
end

@testset "packing for the four widths and several group sizes" begin
    rng = Xoshiro(1)
    for bits in (4, 5, 6, 8), group in GROUPS[bits], range in (:minmax, :search)
        W = randn(rng, Float32, 2group, 7) .* 0.05f0
        q = lLLM.quantize_matrix(W; bits, group, range)
        @test q.bits == bits && q.group == group && q.in == 2group
        @test size(q.codes) == (2group * bits ÷ 32, 7)
        @test size(q.params) == (2, 7)
        @test eltype(q.codes) == UInt32 && eltype(q.params) == UInt32
        c = unpack(q)
        @test all(0 .<= c .<= 2^bits - 1)
        D = lLLM.dequantize(q)
        for j in 1:7, i in 1:2group
            s, o = params(q, (i - 1) ÷ group + 1, j)
            @test D[i, j] == s * Float32(c[i, j]) + o
        end
        @test lLLM.dequantize(q, [3, 5]) == D[:, [3, 5]]
        range == :minmax && @test maximum(c) == 2^bits - 1
    end
end

@testset "the error of a weight, smallest and largest as the range" begin
    rng = Xoshiro(2)
    for bits in (4, 5, 6, 8), group in (GROUPS[bits][1], 32, 64)
        for scale in (1f-4, 0.02f0, 3f0, 300f0)
            W = randn(rng, Float32, 128, 9) .* scale .+ 0.3f0 * scale
            q = lLLM.quantize_matrix(W; bits, group, range = :minmax)
            @test excess(W, q, 2^bits - 1) <= 0
        end
    end
end

@testset "searching for the range" begin
    rng = Xoshiro(3)
    W   = randn(rng, Float32, 256, 12) .* 0.02f0
    W .*= 1f0 .+ 8f0 .* (rand(rng, Float32, 256, 12) .< 0.02f0)
    for bits in (4, 5, 6, 8), group in (32, 64)
        a  = lLLM.quantize_matrix(W; bits, group, range = :minmax)
        b  = lLLM.quantize_matrix(W; bits, group, range = :search)
        Da = lLLM.dequantize(a)
        Db = lLLM.dequantize(b)
        for j in 1:12, k in 1:256 ÷ group
            @test group_error(W, Db, k, j, group) <=
                group_error(W, Da, k, j, group) * (1 + 1e-5) + 1e-12
        end
        @test sum(abs2, Db - W) < sum(abs2, Da - W)
        # the bound that holds: no weight is further off than its range
        for j in 1:12, k in 1:256 ÷ group
            r = (k - 1) * group + 1:k * group
            @test maximum(abs, Db[r, j] - W[r, j]) <=
                maximum(W[r, j]) - minimum(W[r, j]) + 1e-6
        end
    end
end

@testset "constant groups, an outlier, zeros" begin
    W = fill(0.1f0, 64, 2)
    W[:, 2] .= 0
    for range in (:minmax, :search), bits in (4, 5, 6, 8)
        q = lLLM.quantize_matrix(W; bits, group = 64, range)
        D = lLLM.dequantize(q)
        @test D[:, 1] == fill(Float32(Float16(0.1)), 64)
        @test D[:, 2] == zeros(Float32, 64)
        @test unpack(q) == zeros(Int, 64, 2)
    end

    W = fill(0.01f0, 64, 1)
    W[17, 1] = 100f0
    W[1, 1]  = 0.5f0
    q = lLLM.quantize_matrix(W; bits = 4, group = 64, range = :minmax)
    @test excess(W, q, 15) <= 0
    D = lLLM.dequantize(q)
    @test D[17, 1] ≈ 100f0 atol = 0.1
    @test abs(D[1, 1] - 0.5f0) > 0.4
    s  = lLLM.quantize_matrix(W; bits = 4, group = 64, range = :search)
    Ds = lLLM.dequantize(s)
    @test sum(abs2, Ds - W) <= sum(abs2, D - W)

    wide = fill(1f6, 64, 1)
    wide[1] = -1f6
    @test_throws ArgumentError lLLM.quantize_matrix(wide; group = 64)
    nan = zeros(Float32, 64, 1)
    nan[3] = NaN32
    @test_throws ArgumentError lLLM.quantize_matrix(nan; group = 64)
end

@testset "arguments" begin
    W = zeros(Float32, 96, 3)
    @test_throws ArgumentError lLLM.quantize_matrix(W; group = 64)
    @test lLLM.quantize_matrix(W; group = 32) isa QuantizedMatrix
    @test_throws ArgumentError lLLM.quantize_matrix(W; group = 12)
    @test_throws ArgumentError lLLM.quantize_matrix(W; group = 0)
    @test_throws ArgumentError lLLM.quantize_matrix(W; bits = 3, group = 32)
    @test_throws ArgumentError lLLM.quantize_matrix(W; bits = 7, group = 32)
    @test_throws ArgumentError lLLM.quantize_matrix(W; bits = 16, group = 32)
    # the codes of a group must fill whole words
    @test_throws ArgumentError lLLM.quantize_matrix(
        zeros(Float32, 48, 1); bits = 5, group = 16
    )
    @test_throws ArgumentError lLLM.quantize_matrix(
        zeros(Float32, 48, 1); bits = 4, group = 4
    )
    @test lLLM.quantize_matrix(
        zeros(Float32, 48, 1); bits = 6, group = 16
    ) isa QuantizedMatrix
    @test lLLM.quantize_matrix(
        zeros(Float32, 48, 1); bits = 8, group = 4
    ) isa QuantizedMatrix
    @test_throws ArgumentError lLLM.quantize_matrix(
        W; group = 32, range = :median
    )
    @test_throws ArgumentError quantize_model(TINY; bits = 7, dest = "x")
    @test_throws ArgumentError quantize_model(TINY; group = 7, dest = "x")
end

@testset "reference operations on a quantized matrix" begin
    rng = Xoshiro(4)
    W   = randn(rng, Float32, 64, 20)
    q   = lLLM.quantize_matrix(W; group = 32)
    D   = lLLM.dequantize(q)
    x   = randn(rng, Float32, 64)
    X   = randn(rng, Float32, 64, 3)
    @test linear(q, x) ≈ D' * x
    @test linear(q, X) ≈ D' * X
    @test embed(q, Int32[0, 19, 4]) == D[:, [1, 20, 5]]
    @test size(lLLM._cache_array(q, 3, 2)) == (3, 2)
    @test sprint(show, q) == "QuantizedMatrix(64 x 20, 5 bits, group 32)"
end

@testset "uint32 tensors in a safetensors file" begin
    mktempdir() do dir
        a    = rand(UInt32, 3, 4)
        path = joinpath(dir, "t.safetensors")
        write_safetensors(path, ["a" => a, "b" => Float32[1, 2]])
        st = open_safetensors(path)
        @test st["a"].dtype == :U32 && st["a"].shape == [4, 3]
        @test raw_tensor(st, "a") == a
    end
end

# a cache with the tiny model in it, as a downloaded model would be
function tiny_cache(f)
    mktempdir() do cache
        repo = joinpath(cache, "models--test--tiny")
        snap = joinpath(repo, "snapshots", "abc123")
        mkpath(snap)
        cp(TINY, snap; force = true)
        cp(joinpath(TOKS, "tokenizer.json"), joinpath(snap, "tokenizer.json"))
        mkpath(joinpath(repo, "refs"))
        write(joinpath(repo, "refs", "main"), "abc123")
        f(cache)
    end
end

logits(m, ids) = forward!(m, KVCache(m), ids; all_logits = true)
cosine(a, b)   = sum(a .* b) / sqrt(sum(abs2, a) * sum(abs2, b))

@testset "quantize_model: the file, the cache, the CPU" begin
    ids = Int32.(collect(0:31) .* 7 .% 256)
    ref = logits(load_model(TINY), ids)
    tiny_cache() do cache
        @test list_models(cache) == ["test/tiny"]
        for (bits, least) in ((8, 0.999), (6, 0.99), (5, 0.97), (4, 0.9))
            progress = Tuple[]
            out = quantize_model(
                "test/tiny"; bits, group = 32, cache,
                progress = (n, d, t) -> push!(progress, (n, d, t))
            )
            repo = joinpath(cache, "models--test--tiny-q$bits")
            snap = joinpath(repo, "snapshots", "abc123")
            @test out == snap
            @test sort(readdir(out)) ==
                ["config.json", "model.safetensors", "tokenizer.json"]
            @test read(joinpath(repo, "refs", "main"), String) == "abc123"
            @test "test/tiny-q$bits" in list_models(cache)
            @test model_dir("test/tiny-q$bits"; cache) == snap

            @test last(progress)[2] == last(progress)[3]
            @test issorted([p[2] for p in progress])

            st = open_safetensors(joinpath(out, "model.safetensors"))
            @test st.metadata["format"] == "lllm-quant"
            @test st.metadata["version"] == "1"
            @test st.metadata["bits"] == string(bits)
            @test st.metadata["group"] == "32"
            @test st.metadata["source"] == "test/tiny@abc123"
            @test !haskey(st, "lm_head.weight")
            @test !haskey(st, "model.embed_tokens.weight")
            e = st["model.embed_tokens.weight.codes"]
            @test e.dtype == :U32 && e.shape == [256, 64 * bits ÷ 32]
            @test st["model.embed_tokens.weight.params"].shape == [256, 2, 2]
            @test st["model.norm.weight"].dtype == :F32
            @test all(t -> t.offset % 4 == 0, values(st.tensors))

            m = load_model(out)
            @test m isa Model{Matrix{Float32}, Vector{Float32}}
            @test m.head === m.embed
            got = logits(m, ids)
            @test cosine(got, ref) > least
            @info "tiny model: logits differ by" bits maximum(abs, got - ref) maximum(abs, ref)

            # the CPU model is the source with each matrix replaced by its
            # quantized form
            w = open_weights(TINY)
            for (name, mat) in (
                    ("model.embed_tokens.weight", m.embed),
                    ("model.layers.1.mlp.down_proj.weight", m.layers[2].down),
                    ("model.layers.0.self_attn.q_proj.weight", m.layers[1].q)
                )
                want = lLLM.dequantize(lLLM.quantize_matrix(
                    tensor(w, name, Float32); bits, group = 32
                ))
                @test mat == want
            end
            @test m.layers[1].attn_norm == tensor(
                w, "model.layers.0.input_layernorm.weight", Float32
            )
        end
        # again: the same directory is written over
        quantize_model("test/tiny"; group = 32, cache)
        @test_throws ArgumentError quantize_model(
            "test/tiny-q5"; group = 32, cache
        )
        @test_throws ArgumentError quantize_model("test/nothing"; cache)
        # 64 is no group for a matrix of 32 inputs
        @test_throws ArgumentError quantize_model("test/tiny"; cache)
    end
end

@testset "quantize_model: a directory, a destination" begin
    mktempdir() do tmp
        @test_throws ArgumentError quantize_model(TINY; group = 32)
        dest = joinpath(tmp, "out")
        out  = quantize_model(TINY; group = 32, dest, range = :minmax)
        @test out == dest
        st = open_safetensors(joinpath(out, "model.safetensors"))
        @test st.metadata["range"] == "minmax"
        @test isfile(joinpath(out, "config.json"))
        m = load_model(out)
        @test m.layers[1].q isa Matrix{Float32}
        @test_throws ArgumentError quantize_model(
            out; group = 32, dest = joinpath(tmp, "again")
        )
    end
end

@testset "classes: another width for the embedding, attention or MLP" begin
    mktempdir() do tmp
        @test_throws ArgumentError quantize_model(
            TINY; group = 32, dest = joinpath(tmp, "a"),
            classes = (head = 8,)
        )
        @test_throws ArgumentError quantize_model(
            TINY; group = 32, dest = joinpath(tmp, "b"),
            classes = (embed = 7,)
        )
        out = quantize_model(
            TINY; group = 32, dest = joinpath(tmp, "c"),
            classes = (embed = 8, mlp = 8)
        )
        m = load_model(out)
        @test m.embed isa Matrix{Float32}
        w = open_weights(out)
        bits(name, dims) = lLLM._qtensors(w, name, dims).bits
        @test bits("model.embed_tokens.weight", (64, 256)) == 8
        @test bits("model.layers.0.mlp.up_proj.weight", (64, 32)) == 8
        @test bits("model.layers.0.self_attn.q_proj.weight", (64, 96)) == 5
    end
end

@testset "bits may differ between tensors" begin
    mktempdir() do tmp
        w     = open_weights(TINY)
        names = sort!(collect(keys(w)))
        filter!(!=("lm_head.weight"), names)
        bitsfor(n) = startswith(n, "model.embed") ? 6 : 5
        plan = lLLM._plan(w, names, 32, bitsfor)
        meta = Dict(
            "format" => "lllm-quant", "version" => "1", "group" => "32",
            "bits"   => "5"
        )
        path = joinpath(tmp, "model.safetensors")
        lLLM._write_quantized(path, w, plan, 32, meta, :minmax, nothing)
        cp(joinpath(TINY, "config.json"), joinpath(tmp, "config.json"))
        m = load_model(tmp)
        for (name, mat) in (
                ("model.embed_tokens.weight", m.embed),
                ("model.layers.0.mlp.up_proj.weight", m.layers[1].up)
            )
            want = lLLM.dequantize(lLLM.quantize_matrix(
                tensor(w, name, Float32);
                bits = bitsfor(name), group = 32, range = :minmax
            ))
            @test mat == want
        end
        qw = open_weights(tmp)
        q  = lLLM._qtensors(qw, "model.embed_tokens.weight", (64, 256))
        @test q.bits == 6
        q  = lLLM._qtensors(qw, "model.layers.0.mlp.up_proj.weight", (64, 32))
        @test q.bits == 5
    end
end

# the tensors of a quantized model as a list that can be changed and written
function quantized_tensors(dir)
    st = open_safetensors(joinpath(dir, "model.safetensors"))
    return st.metadata, Pair{String, Any}[
        name => copy(raw_tensor(st, name)) for name in sort!(collect(keys(st)))
    ]
end

@testset "files that cannot be read" begin
    mktempdir() do tmp
        good = quantize_model(TINY; group = 32, dest = joinpath(tmp, "good"))
        meta, tensors = quantized_tensors(good)
        function variant(name, meta, tensors)
            dir = joinpath(tmp, name)
            mkpath(dir)
            cp(joinpath(good, "config.json"), joinpath(dir, "config.json"))
            write_safetensors(
                joinpath(dir, "model.safetensors"), tensors; metadata = meta
            )
            return dir
        end
        without(name) = filter(p -> p.first != name, tensors)
        up = "model.layers.0.mlp.up_proj.weight"

        @test load_model(variant("same", meta, tensors)) isa Model
        @test_throws FormatError load_model(variant(
            "newer", merge(meta, Dict("version" => "2")), tensors
        ))
        @test_throws FormatError load_model(variant(
            "noversion", merge(meta, Dict("version" => "x")), tensors
        ))
        @test_throws FormatError load_model(variant(
            "nogroup", merge(meta, Dict("group" => "12")), tensors
        ))
        @test_throws FormatError load_model(variant(
            "nometa", Dict("format" => "other"), tensors
        ))
        @test_throws FormatError load_model(variant(
            "noparams", meta, without(up * ".params")
        ))
        @test_throws FormatError load_model(variant(
            "nocodes", meta, without(up * ".codes")
        ))
        @test_throws FormatError load_model(variant(
            "noembed", meta,
            filter(p -> !startswith(p.first, "model.embed"), tensors)
        ))
        broken = map(tensors) do (n, a)
            n == up * ".codes" ? (n => a[1:end - 1, :]) : (n => a)
        end
        @test_throws FormatError load_model(variant("short", meta, broken))
        @test_throws FormatError load_model(variant(
            "group64", merge(meta, Dict("group" => "64")), tensors
        ))
        err = try
            load_model(variant("named", meta, without("model.norm.weight")))
        catch e
            e
        end
        @test occursin("model.norm.weight", err.msg)
    end
end

@testset "the quantize command" begin
    mktempdir() do tmp
        dest = joinpath(tmp, "q8")
        buf  = IOBuffer()
        err  = mktemp() do path, io
            redirect_stderr(io) do
                code = lLLM.main(
                    [
                        "quantize", TINY, "--bits", "8", "--group", "32",
                        "--dest", dest
                    ];
                    output = buf
                )
                @test code == 0
            end
            flush(io)
            read(path, String)
        end
        @test String(take!(buf)) == dest * "\n"
        @test occursin("100 %", err)
        st = open_safetensors(joinpath(dest, "model.safetensors"))
        @test st.metadata["bits"] == "8"
        @test load_model(dest) isa Model
    end

    tiny_cache() do cache
        buf = IOBuffer()
        redirect_stderr(devnull) do
            @test lLLM.main(
                ["quantize", "test/tiny", "--group=32", "--models-dir", cache];
                output = buf
            ) == 0
        end
        dir = strip(String(take!(buf)))
        @test dir == joinpath(
            cache, "models--test--tiny-q5", "snapshots", "abc123"
        )
        names = IOBuffer()
        @test lLLM.main(["models", "--models-dir", cache]; output = names) == 0
        @test split(String(take!(names))) == ["test/tiny", "test/tiny-q5"]
    end

    redirect_stderr(devnull) do
        out = IOBuffer()
        for args in (
                ["quantize"], ["quantize", "a", "b"],
                ["quantize", "a", "--bits", "7"],
                ["quantize", "a", "--group", "12"],
                ["quantize", "a", "--group", "40"],
                ["quantize", "a", "--bits", "6", "--group", "8"],
                ["quantize", "a", "--json"], ["quantize", "a", "--bits"]
            )
            @test lLLM.main(args; output = out) == 2
        end
        @test lLLM.main(["quantize", "no/such"]; output = out) == 1
        @test lLLM.main(
            ["quantize", "no/such", "--bits", "8", "--group", "4"];
            output = out
        ) == 1
        @test lLLM.main(["quantize", TINY, "--group", "32"]; output = out) == 1
    end
end
