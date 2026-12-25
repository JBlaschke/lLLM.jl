# model directories in the Hugging Face cache, download, shards.
# The contract is docs/architecture.md, section 6.

import Downloads
import SHA

export hf_cache_dir, model_dir, list_models, download_model
export WeightFiles, open_weights

"""
    hf_cache_dir() -> String

`\$HF_HUB_CACHE`, else `\$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
"""
function hf_cache_dir()
    haskey(ENV, "HF_HUB_CACHE") && return ENV["HF_HUB_CACHE"]
    haskey(ENV, "HF_HOME") && return joinpath(ENV["HF_HOME"], "hub")
    return joinpath(homedir(), ".cache", "huggingface", "hub")
end

function _check_name(name, what)
    parts = split(name, '/')
    if isempty(name) || any(p -> p in ("", ".", ".."), parts)
        throw(ArgumentError("invalid $what: $(repr(name))"))
    end
    return nothing
end

function _repo_dir(name, cache = hf_cache_dir())
    return joinpath(cache, "models--" * replace(name, "/" => "--"))
end

const _SHARD = r"^model-(\d{5})-of-(\d{5})\.safetensors$"

# The weight files of a model directory, in order, or nothing.
function _weight_paths(dir)
    single = joinpath(dir, "model.safetensors")
    isfile(single) && return [single]
    isdir(dir) || return nothing
    shards = Dict{Int, Dict{Int, String}}()
    for f in readdir(dir)
        m = match(_SHARD, f)
        m === nothing && continue
        total = parse(Int, m[2])
        get!(shards, total, Dict{Int, String}())[parse(Int, m[1])] = f
    end
    for total in sort!(collect(keys(shards)))
        found = shards[total]
        if total > 0 && all(i -> haskey(found, i), 1:total)
            return [joinpath(dir, found[i]) for i in 1:total]
        end
    end
    return nothing
end

function _usable(dir)
    config = joinpath(dir, "config.json")
    isfile(config) || return false
    isfile(joinpath(dir, "tokenizer.json")) || return false
    _weight_paths(dir) === nothing && return false
    try
        type = JSON.parsefile(config)["model_type"]
        return haskey(_FAMILIES, type)
    catch
        return false
    end
end

function _snapshot(name, revision, cache = hf_cache_dir())
    repo = _repo_dir(name, cache)
    ref  = joinpath(repo, "refs", revision)
    if isfile(ref)
        snapshot = joinpath(repo, "snapshots", strip(read(ref, String)))
        isdir(snapshot) && return snapshot
    end
    snapshot = joinpath(repo, "snapshots", revision)
    return isdir(snapshot) ? snapshot : nothing
end

"""
    model_dir(name; revision = "main", cache = hf_cache_dir())
        -> Union{String, Nothing}

`name` is a directory, which is returned as it is, or `"org/name"`, which
is looked up in the Hugging Face cache `cache` (`nothing` if it is not
there). `revision` is a branch name or a commit hash.
"""
function model_dir(
            name::AbstractString;
            revision::AbstractString = "main", cache = hf_cache_dir()
        )
    isdir(name) && return String(name)
    _check_name(name, "model name")
    _check_name(revision, "revision")
    return _snapshot(name, revision, cache)
end

"""
    list_models(cache = hf_cache_dir()) -> Vector{String}

The `"org/name"` of every model in the cache directory `cache` that has a
usable snapshot: a supported `config.json`, `tokenizer.json` and weights.
"""
function list_models(cache::AbstractString = hf_cache_dir())
    isdir(cache) || return String[]
    models = String[]
    for entry in readdir(cache)
        startswith(entry, "models--") || continue
        snapshots = joinpath(cache, entry, "snapshots")
        isdir(snapshots) || continue
        if any(s -> _usable(joinpath(snapshots, s)), readdir(snapshots))
            push!(models, replace(chopprefix(entry, "models--"), "--" => "/"))
        end
    end
    return sort!(models)
end

# --- download ---------------------------------------------------------------

# One file of a model repository. `size` and `sha256` are nothing when the
# server does not say.
struct _RemoteFile
    name::String
    size::Union{Nothing, Int}
    sha256::Union{Nothing, String}
end

const _FIXED_FILES = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json",
]

function _escape(s)
    io = IOBuffer()
    for b in codeunits(s)
        c = Char(b)
        if isascii(c) && (isletter(c) || isdigit(c) || c in "-_.~")
            write(io, c)
        else
            write(io, '%', uppercase(string(b; base = 16, pad = 2)))
        end
    end
    return String(take!(io))
end

function _headers()
    token = get(ENV, "HF_TOKEN", "")
    return isempty(token) ? Pair{String, String}[] :
        ["Authorization" => "Bearer $token"]
end

# The reply of `<endpoint>/api/models/<name>/revision/<revision>?blobs=true`.
function _parse_listing(json)
    sha = get(json, "sha", nothing)
    sha isa AbstractString || throw(FormatError("listing has no \"sha\""))
    files = _RemoteFile[]
    for sibling in get(json, "siblings", [])
        lfs  = get(sibling, "lfs", nothing)
        size = get(sibling, "size", nothing)
        hash = lfs === nothing ? nothing : get(lfs, "sha256", nothing)
        push!(files, _RemoteFile(
            String(sibling["rfilename"]),
            size === nothing ? nothing : Int(size),
            hash === nothing ? nothing : lowercase(String(hash)),
        ))
    end
    return String(sha), files
end

function _hub_listing(endpoint, name, revision)
    url = string(
        endpoint, "/api/models/", name, "/revision/", _escape(revision),
        "?blobs=true"
    )
    return mktempdir() do tmp
        file = joinpath(tmp, "listing.json")
        Downloads.download(url, file; headers = _headers())
        _parse_listing(_read_json(file))
    end
end

# The files to fetch out of a repository listing.
function _wanted(files::Vector{_RemoteFile}, name)
    byname = Dict(f.name => f for f in files)
    for required in ("config.json", "tokenizer.json")
        haskey(byname, required) ||
            throw(FormatError("$name has no $required"))
    end
    wanted = [byname[f] for f in _FIXED_FILES if haskey(byname, f)]
    if haskey(byname, "model.safetensors")
        push!(wanted, byname["model.safetensors"])
    else
        shards = sort!(filter(f -> match(_SHARD, f.name) !== nothing, files);
            by = f -> f.name)
        isempty(shards) &&
            throw(FormatError("$name has no safetensors weights"))
        total = parse(Int, match(_SHARD, shards[1].name)[2])
        found = [f for f in shards if parse(Int, match(_SHARD, f.name)[2]) == total]
        length(found) == total ||
            throw(FormatError("$name has an incomplete set of shards"))
        append!(wanted, found)
    end
    return wanted
end

function _sha256_hex(path)
    return open(path) do io
        bytes2hex(SHA.sha256(io))
    end
end

function _check_file(path, file::_RemoteFile)
    if file.size !== nothing && filesize(path) != file.size
        throw(FormatError(
            "$(file.name): $(filesize(path)) bytes, expected $(file.size)"
        ))
    end
    if file.sha256 !== nothing && _sha256_hex(path) != file.sha256
        throw(FormatError("$(file.name): SHA-256 does not match"))
    end
    return nothing
end

# Fetch `url` into `part`, continuing a partial file with a Range request.
# A server that ignores the range sends the whole file, which replaces it.
function _fetch(url, part, expected, progress)
    have = isfile(part) ? filesize(part) : 0
    if expected !== nothing && have > expected
        rm(part)
        have = 0
    end
    callback = progress === nothing ? nothing :
        (total, now) -> progress(have + now, expected === nothing ? total : expected)
    if have == 0
        Downloads.download(url, part; headers = _headers(), progress = callback)
        return nothing
    end
    rest     = part * ".range"
    response = Downloads.request(
        url;
        output   = rest,
        headers  = [_headers(); "Range" => "bytes=$have-"],
        progress = callback,
    )
    if response.status == 206
        open(part, "a") do out
            open(io -> write(out, io), rest)
        end
        rm(rest)
    else
        mv(rest, part; force = true)
    end
    return nothing
end

"""
    download_model(name; revision = "main", endpoint = ..., progress = nothing)
        -> String

Fetch the files of `name` (`"org/name"`) into the Hugging Face cache and
return the snapshot directory. `endpoint` defaults to `\$HF_ENDPOINT`, else
`https://huggingface.co`; a token in `\$HF_TOKEN` is sent along. Files that
are complete are skipped, a partial download is continued, and sizes and
SHA-256 sums are checked (`FormatError` on a mismatch). `progress`, if
given, is called as `progress(file, bytes_done, bytes_total)`.
"""
function download_model(
            name::AbstractString;
            revision::AbstractString = "main",
            endpoint::AbstractString = get(
                ENV, "HF_ENDPOINT", "https://huggingface.co"
            ),
            progress = nothing,
            listing  = _hub_listing
        )
    _check_name(name, "model name")
    _check_name(revision, "revision")
    endpoint = rstrip(endpoint, '/')
    sha, files = listing(endpoint, name, revision)
    wanted     = _wanted(files, name)
    repo       = _repo_dir(name)
    snapshot   = joinpath(repo, "snapshots", sha)
    mkpath(snapshot)
    for file in wanted
        dest = joinpath(snapshot, file.name)
        if isfile(dest) && (file.size === nothing || filesize(dest) == file.size)
            continue
        end
        url  = string(
            endpoint, "/", name, "/resolve/", _escape(sha), "/",
            join(_escape.(split(file.name, '/')), "/")
        )
        part = joinpath(snapshot, file.name * ".incomplete")
        mkpath(dirname(part))
        callback = progress === nothing ? nothing :
            (done, total) -> progress(file.name, done, total)
        _fetch(url, part, file.size, callback)
        try
            _check_file(part, file)
        catch
            rm(part; force = true)
            rethrow()
        end
        mv(part, dest; force = true)
    end
    if revision != sha
        ref = joinpath(repo, "refs", revision)
        mkpath(dirname(ref))
        write(ref, sha)
    end
    return snapshot
end

# --- weights ----------------------------------------------------------------

"""
    WeightFiles

The weights of a model, in one file or in shards. `index` maps a tensor
name to its position in `files`.
"""
struct WeightFiles
    files::Vector{SafeTensors}
    index::Dict{String, Int}
end

"""
    open_weights(dir) -> WeightFiles

Open `model.safetensors`, or every shard `model-XXXXX-of-YYYYY.safetensors`
of a model directory.
"""
function open_weights(dir::AbstractString)
    isdir(dir) || throw(ArgumentError("no such directory: $dir"))
    paths = _weight_paths(dir)
    if paths === nothing
        throw(ArgumentError(
            "no model.safetensors, and no complete set of shards, in $dir"
        ))
    end
    files = SafeTensors[open_safetensors(p) for p in paths]
    index = Dict{String, Int}()
    for (i, st) in enumerate(files), name in keys(st)
        if haskey(index, name)
            throw(FormatError(
                "tensor \"$name\" is in both $(files[index[name]].path) " *
                "and $(st.path)"
            ))
        end
        index[name] = i
    end
    return WeightFiles(files, index)
end

Base.keys(w::WeightFiles)   = keys(w.index)
Base.length(w::WeightFiles) = length(w.index)
Base.haskey(w::WeightFiles, name::AbstractString) = haskey(w.index, name)
Base.getindex(w::WeightFiles, name::AbstractString) =
    w.files[w.index[name]][name]

raw_tensor(w::WeightFiles, name::AbstractString) =
    raw_tensor(w.files[w.index[name]], name)

tensor(w::WeightFiles, name::AbstractString, T::Type) =
    tensor(w.files[w.index[name]], name, T)
