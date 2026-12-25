using SHA, Sockets
import JSON

const CONFIG = """{"model_type": "qwen3", "vocab_size": 8, "hidden_size": 4,
    "intermediate_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2}"""

# a model directory with the files named, weights as one file or shards
function make_snapshot(dir; weights = :single, tokenizer = true,
        config = CONFIG)
    mkpath(dir)
    write(joinpath(dir, "config.json"), config)
    tokenizer && write(joinpath(dir, "tokenizer.json"), "{}")
    a = Float32[1, 2, 3]
    b = reshape(Float32.(1:6), 2, 3)
    if weights == :single
        write_safetensors(
            joinpath(dir, "model.safetensors"), ["a" => a, "b" => b]
        )
    elseif weights == :shards
        write_safetensors(
            joinpath(dir, "model-00001-of-00002.safetensors"), ["a" => a]
        )
        write_safetensors(
            joinpath(dir, "model-00002-of-00002.safetensors"), ["b" => b]
        )
    elseif weights == :partial
        write_safetensors(
            joinpath(dir, "model-00001-of-00002.safetensors"), ["a" => a]
        )
    end
    return dir
end

function make_cache(f)
    mktempdir() do cache
        withenv("HF_HUB_CACHE" => cache, "HF_HOME" => nothing) do
            f(cache)
        end
    end
end

function add_model(cache, name, hash; revision = "main", kwargs...)
    repo = joinpath(cache, "models--" * replace(name, "/" => "--"))
    mkpath(joinpath(repo, "refs"))
    write(joinpath(repo, "refs", revision), hash)
    return make_snapshot(joinpath(repo, "snapshots", hash); kwargs...)
end

@testset "hf_cache_dir" begin
    withenv("HF_HUB_CACHE" => "/a/b", "HF_HOME" => "/c") do
        @test hf_cache_dir() == "/a/b"
    end
    withenv("HF_HUB_CACHE" => nothing, "HF_HOME" => "/c") do
        @test hf_cache_dir() == joinpath("/c", "hub")
    end
    withenv("HF_HUB_CACHE" => nothing, "HF_HOME" => nothing) do
        @test hf_cache_dir() ==
              joinpath(homedir(), ".cache", "huggingface", "hub")
    end
end

@testset "model_dir and list_models" begin
    make_cache() do cache
        @test list_models() == String[]
        @test model_dir("org/none") === nothing

        one = add_model(cache, "org/one", "a"^40)
        two = add_model(cache, "org/two", "b"^40; weights = :shards)
        add_model(cache, "org/other-rev", "c"^40; revision = "dev")
        add_model(cache, "org/noweights", "d"^40; weights = :none)
        add_model(cache, "org/partial", "e"^40; weights = :partial)
        add_model(cache, "org/notok", "f"^40; tokenizer = false)
        add_model(cache, "org/llama", "1"^40;
            config = replace(CONFIG, "qwen3" => "llama"))
        add_model(cache, "org/badjson", "2"^40; config = "{")
        add_model(cache, "solo", "3"^40)
        mkpath(joinpath(cache, "datasets--org--data"))
        mkpath(joinpath(cache, ".locks"))

        @test model_dir("org/one") == one
        @test model_dir("org/two") == two
        @test model_dir("org/one"; revision = "main") == one
        @test model_dir("org/one"; revision = "dev") === nothing
        @test model_dir("org/other-rev"; revision = "dev") ==
              joinpath(cache, "models--org--other-rev", "snapshots", "c"^40)
        # a commit hash works as a revision, too
        @test model_dir("org/one"; revision = "a"^40) == one
        # a ref that points nowhere
        write(joinpath(cache, "models--org--one", "refs", "gone"), "9"^40)
        @test model_dir("org/one"; revision = "gone") === nothing
        # a directory is returned as it is
        @test model_dir(one) == one
        @test model_dir(cache) == cache
        @test_throws ArgumentError model_dir("../x")
        @test_throws ArgumentError model_dir("org/one"; revision = "../x")

        @test list_models() == ["org/one", "org/other-rev", "org/two", "solo"]
    end
end

@testset "open_weights" begin
    mktempdir() do dir
        make_snapshot(joinpath(dir, "single"))
        w = open_weights(joinpath(dir, "single"))
        @test w isa WeightFiles
        @test length(w.files) == 1
        @test sort!(collect(keys(w))) == ["a", "b"]
        @test haskey(w, "a") && !haskey(w, "c")
        @test w["b"].shape == [3, 2]
        @test raw_tensor(w, "b") == reshape(Float32.(1:6), 2, 3)
        @test tensor(w, "a", Float32) == Float32[1, 2, 3]

        make_snapshot(joinpath(dir, "shards"); weights = :shards)
        w = open_weights(joinpath(dir, "shards"))
        @test length(w.files) == 2
        @test sort!(collect(keys(w))) == ["a", "b"]
        @test w.index["a"] == 1
        @test w.index["b"] == 2
        @test raw_tensor(w, "b") == reshape(Float32.(1:6), 2, 3)
        @test tensor(w, "a", Float32) == Float32[1, 2, 3]
        @test w["a"].dtype == :F32
        @test_throws KeyError w["c"]

        make_snapshot(joinpath(dir, "partial"); weights = :partial)
        @test_throws ArgumentError open_weights(joinpath(dir, "partial"))
        make_snapshot(joinpath(dir, "none"); weights = :none)
        @test_throws ArgumentError open_weights(joinpath(dir, "none"))
        @test_throws ArgumentError open_weights(joinpath(dir, "missing"))

        # the same tensor in two shards
        make_snapshot(joinpath(dir, "dup"); weights = :shards)
        write_safetensors(
            joinpath(dir, "dup", "model-00002-of-00002.safetensors"),
            ["a" => Float32[1]]
        )
        @test_throws FormatError open_weights(joinpath(dir, "dup"))
    end
end

# --- download ---------------------------------------------------------------

sha256_hex(bytes) = bytes2hex(SHA.sha256(bytes))

# files of a fake repository: name => bytes
function repo_files()
    config = Vector{UInt8}(CONFIG)
    return Dict(
        "config.json"             => config,
        "generation_config.json"  => Vector{UInt8}("""{"top_k": 5}"""),
        "tokenizer.json"          => Vector{UInt8}("{}"),
        "tokenizer_config.json"   => Vector{UInt8}("{}"),
        "model-00001-of-00002.safetensors" => rand(UInt8, 3000),
        "model-00002-of-00002.safetensors" => rand(UInt8, 2000),
    )
end

# a repository served from a directory through file:// URLs
function serve_files(f, files, sha)
    mktempdir() do srv
        base = joinpath(srv, "org", "name", "resolve", sha)
        mkpath(base)
        for (name, bytes) in files
            write(joinpath(base, name), bytes)
        end
        f("file://" * srv)
    end
end

function fake_listing(files, sha; sums = true, sizes = true, extra = [])
    remote = [lLLM._RemoteFile(
        name,
        sizes ? length(bytes) : nothing,
        sums ? sha256_hex(bytes) : nothing
    ) for (name, bytes) in files]
    append!(remote, extra)
    return (endpoint, name, revision) -> (sha, remote)
end

@testset "download_model" begin
    sha = "0123456789abcdef"^2 * "01234567"
    files = repo_files()
    # in the listing but not wanted: the server has no such files
    extra = [
        lLLM._RemoteFile("README.md", 10, nothing),
        lLLM._RemoteFile("onnx/model.onnx", 10, nothing),
        lLLM._RemoteFile("model-00001-of-00003.safetensors", 10, nothing),
    ]
    serve_files(files, sha) do endpoint
        make_cache() do cache
            seen = Tuple{String, Int, Int}[]
            progress = (file, done, total) -> push!(seen, (file, done, total))
            dir = download_model(
                "org/name"; endpoint, progress,
                listing = fake_listing(files, sha; extra)
            )
            @test dir == joinpath(
                cache, "models--org--name", "snapshots", sha
            )
            @test sort!(readdir(dir)) == sort!(collect(keys(files)))
            for (name, bytes) in files
                @test read(joinpath(dir, name)) == bytes
            end
            @test read(
                joinpath(cache, "models--org--name", "refs", "main"), String
            ) == sha
            @test model_dir("org/name") == dir
            @test !isempty(seen)
            @test all(s -> s[2] <= s[3], seen)
            @test "model-00002-of-00002.safetensors" in first.(seen)

            # complete files are skipped: change the server, nothing is fetched
            for name in keys(files)
                rm(joinpath(
                    endpoint[8:end], "org", "name", "resolve", sha, name
                ))
            end
            @test download_model(
                "org/name"; endpoint,
                listing = fake_listing(files, sha; extra)
            ) == dir

            # a missing or short file is fetched again
            write(joinpath(dir, "config.json"), "short")
            @test_throws Exception download_model(
                "org/name"; endpoint,
                listing = fake_listing(files, sha; extra)
            )
        end
    end

    # a file with the wrong checksum is rejected and not kept
    bad = Dict(files)
    bad["tokenizer.json"] = Vector{UInt8}("[]")
    serve_files(bad, sha) do endpoint
        make_cache() do cache
            err = try
                download_model(
                    "org/name"; endpoint,
                    listing = fake_listing(files, sha; extra)
                )
            catch e
                e
            end
            @test err isa FormatError
            @test occursin("SHA-256", err.msg)
            snapshot = joinpath(
                cache, "models--org--name", "snapshots", sha
            )
            @test !isfile(joinpath(snapshot, "tokenizer.json"))
            @test !isfile(joinpath(snapshot, "tokenizer.json.incomplete"))
            # no ref: the download did not finish
            @test model_dir("org/name") === nothing
        end
    end
    # a file of the wrong size
    serve_files(files, sha) do endpoint
        make_cache() do cache
            sized = fake_listing(files, sha; sums = false)
            wrong = (e, n, r) -> begin
                s, remote = sized(e, n, r)
                s, [f.name == "config.json" ?
                    lLLM._RemoteFile(f.name, f.size + 1, nothing) : f
                    for f in remote]
            end
            err = try
                download_model("org/name"; endpoint, listing = wrong)
            catch e
                e
            end
            @test err isa FormatError
            @test occursin("bytes", err.msg)
            # without sizes or sums the files are taken as they are
            dir = download_model(
                "org/name"; endpoint,
                listing = fake_listing(files, sha; sums = false, sizes = false)
            )
            @test read(joinpath(dir, "tokenizer.json")) == files["tokenizer.json"]
        end
    end

    # a revision that is a commit hash needs no ref
    serve_files(files, sha) do endpoint
        make_cache() do cache
            dir = download_model(
                "org/name"; endpoint, revision = sha,
                listing = fake_listing(files, sha)
            )
            @test !isdir(joinpath(cache, "models--org--name", "refs"))
            @test model_dir("org/name"; revision = sha) == dir
        end
    end

    # unusable repositories
    serve_files(files, sha) do endpoint
        make_cache() do cache
            few = Dict(k => v for (k, v) in files if k != "config.json")
            @test_throws FormatError download_model(
                "org/name"; endpoint, listing = fake_listing(few, sha)
            )
            few = Dict(k => v for (k, v) in files if !startswith(k, "model-"))
            @test_throws FormatError download_model(
                "org/name"; endpoint, listing = fake_listing(few, sha)
            )
            few = Dict(
                k => v for (k, v) in files
                if k != "model-00002-of-00002.safetensors"
            )
            @test_throws FormatError download_model(
                "org/name"; endpoint, listing = fake_listing(few, sha)
            )
            @test_throws ArgumentError download_model("../name")
        end
    end
end

@testset "the Hub listing" begin
    json = JSON.parse("""{
        "id": "org/name", "sha": "abc123",
        "siblings": [
            {"rfilename": "config.json", "size": 726,
             "blobId": "deadbeef"},
            {"rfilename": "model.safetensors", "size": 1503300328,
             "blobId": "cafe", "lfs": {"sha256": "AABB", "size": 1503300328,
             "pointerSize": 135}},
            {"rfilename": ".gitattributes"}
        ]
    }""")
    sha, files = lLLM._parse_listing(json)
    @test sha == "abc123"
    @test [f.name for f in files] ==
          ["config.json", "model.safetensors", ".gitattributes"]
    @test [f.size for f in files] == [726, 1503300328, nothing]
    @test [f.sha256 for f in files] == [nothing, "aabb", nothing]
    @test_throws FormatError lLLM._parse_listing(JSON.parse("""{"siblings":[]}"""))
    @test lLLM._escape("refs/pr/1") == "refs%2Fpr%2F1"
    @test lLLM._escape("a-b_c.d~e") == "a-b_c.d~e"
end

# A small HTTP server for one file, with or without Range support.
function http_server(bytes; ranges = true)
    server = Sockets.listen(Sockets.localhost, 0)
    port   = Int(getsockname(server)[2])
    seen   = String[]
    task   = @async begin
        while isopen(server)
            sock = try
                accept(server)
            catch
                break
            end
            try
                request = String[]
                while true
                    line = strip(readline(sock))
                    isempty(line) && break
                    push!(request, line)
                end
                range = findfirst(l -> startswith(lowercase(l), "range:"), request)
                from  = 0
                if ranges && range !== nothing
                    from = parse(Int, match(r"bytes=(\d+)-", request[range])[1])
                end
                range === nothing || push!(seen, request[range])
                body = bytes[from + 1:end]
                status = from > 0 ? "206 Partial Content" : "200 OK"
                write(sock, "HTTP/1.1 $status\r\n")
                write(sock, "Content-Length: $(length(body))\r\n")
                write(sock, "Connection: close\r\n\r\n")
                write(sock, body)
            catch
            finally
                close(sock)
            end
        end
    end
    return (url = "http://127.0.0.1:$port", seen, server, task)
end

@testset "resume" begin
    sha   = "f"^40
    bytes = rand(UInt8, 200_000)
    files = Dict(
        "config.json"    => Vector{UInt8}(CONFIG),
        "tokenizer.json" => Vector{UInt8}("{}"),
        "model.safetensors" => bytes,
    )
    for ranges in (true, false)
        srv = http_server(bytes; ranges)
        try
            make_cache() do cache
                snapshot = joinpath(
                    cache, "models--org--name", "snapshots", sha
                )
                mkpath(snapshot)
                # a partial download, as an interrupted run leaves it
                write(
                    joinpath(snapshot, "model.safetensors.incomplete"),
                    bytes[1:70_000]
                )
                # the small files are there already, so only the weights
                # come from the server
                for (k, v) in files
                    k == "model.safetensors" && continue
                    write(joinpath(snapshot, k), v)
                end
                dir = download_model(
                    "org/name"; endpoint = srv.url,
                    listing = fake_listing(files, sha)
                )
                @test read(joinpath(dir, "model.safetensors")) == bytes
                @test readdir(dir) == sort!(collect(keys(files)))
                @test srv.seen == ["Range: bytes=70000-"]
            end
        finally
            close(srv.server)
        end
    end
end

@testset "_hub_listing over HTTP" begin
    reply = Vector{UInt8}("""{"sha": "abc", "siblings": [
        {"rfilename": "config.json", "size": 5}]}""")
    srv = http_server(reply)
    try
        sha, files = lLLM._hub_listing(srv.url, "org/name", "refs/pr/1")
        @test sha == "abc"
        @test files == [lLLM._RemoteFile("config.json", 5, nothing)]
    finally
        close(srv.server)
    end
end
