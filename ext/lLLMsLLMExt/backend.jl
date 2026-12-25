# LocalBackend: options, model loading, the memory budget, discovery.

const LOCAL_DEVICES = ("auto", "metal", "cpu")
const LOCAL_OPTIONS = ("device", "models_dir", "memory_gb", "max_context")

# A loaded model, shared by the sessions that use it.
struct LocalLoaded
    model::Any
    tokenizer::Any
    family::Symbol
    limit::Int          # positions of the model, before `max_context`
end

"""
    LocalBackend(; device = "auto", models_dir = nothing, memory_gb = 8.0,
                   max_context = nothing, loader = nothing)
    LocalBackend(cfg::sLLM.BackendConfig)

The `local` backend of sLLM: lLLM's models run in this process. The second
form is what `Engine` calls, with the options of `[backends.local]`; an
unknown or ill-typed option is an `ArgumentError`. Options:

- `device`: `"auto"` (the GPU when lLLM's Metal extension is loaded and the
  model loads there, else the CPU), `"metal"` or `"cpu"`.
- `models_dir`: a Hugging Face cache directory to find `org/name` models
  in; default `lLLM.hf_cache_dir()`.
- `memory_gb`: the budget for the KV caches of sessions (not the weights).
  When the caches of all sessions exceed it, the least recently used idle
  or waiting sessions lose theirs; their next turn prefills again.
- `max_context`: a limit of tokens for prompt plus reply, below the
  model's own.

`loader(native::String, device::Symbol) -> (model, tokenizer)` replaces
loading from disk; tests use it to serve stand-in models.
"""
mutable struct LocalBackend <: sLLM.AbstractBackend
    device::String
    models_dir::Union{Nothing,String}
    memory_bytes::Int
    max_context::Union{Nothing,Int}
    loader::Any
    lock::ReentrantLock         # sessions, tick, shut_down
    gen_lock::ReentrantLock     # one generation or load at a time; models
    models::Dict{String,LocalLoaded}
    sessions::Vector{Any}
    tick::Int
    shut_down::Bool
end

function LocalBackend(;
            device::AbstractString = "auto", models_dir = nothing,
            memory_gb::Real = 8.0, max_context = nothing, loader = nothing
        )
    device in LOCAL_DEVICES || throw(ArgumentError(
        "local backend: `device` must be one of " *
        "$(join(LOCAL_DEVICES, ", ")), got `$device`"
    ))
    memory_gb > 0 || throw(ArgumentError(
        "local backend: `memory_gb` must be positive"
    ))
    if max_context !== nothing && max_context < 1
        throw(ArgumentError("local backend: `max_context` must be positive"))
    end
    return LocalBackend(
        String(device),
        models_dir === nothing ? nothing : String(models_dir),
        round(Int, memory_gb * 1024^3),
        max_context === nothing ? nothing : Int(max_context),
        loader,
        ReentrantLock(), ReentrantLock(), Dict{String,LocalLoaded}(),
        Any[], 0, false
    )
end

function LocalBackend(cfg::BackendConfig)
    o = cfg.options
    for key in keys(o)
        key in LOCAL_OPTIONS || throw(ArgumentError(
            "local backend: unknown option `$key` " *
            "(known: $(join(LOCAL_OPTIONS, ", ")))"
        ))
    end
    function take(key, T, default)
        haskey(o, key) || return default
        o[key] isa T || throw(ArgumentError(
            "local backend: `$key` must be of type $T, got $(typeof(o[key]))"
        ))
        return o[key]
    end
    return LocalBackend(;
        device      = take("device", String, "auto"),
        models_dir  = take("models_dir", String, nothing),
        memory_gb   = take("memory_gb", Real, 8.0),
        max_context = take("max_context", Integer, nothing)
    )
end

sLLM.backend_name(::LocalBackend) = "local"

#______________________________________________________________________________
# Models on disk
#

# The directory of `native`: a directory path as it is, or `org/name` in the
# cache of `b`. `nothing` if there is none.
function _local_dir(b::LocalBackend, native::AbstractString)
    isdir(native) && return String(native)
    occursin('/', native) || return nothing
    b.models_dir === nothing && return lLLM.model_dir(native)
    parts = split(native, '/')
    if any(p -> p in ("", ".", ".."), parts)
        throw(ArgumentError("invalid model name"))
    end
    repo = joinpath(b.models_dir, "models--" * replace(native, "/" => "--"))
    ref  = joinpath(repo, "refs", "main")
    if isfile(ref)
        snapshot = joinpath(repo, "snapshots", strip(read(ref, String)))
        isdir(snapshot) && return snapshot
    end
    snapshot = joinpath(repo, "snapshots", "main")
    return isdir(snapshot) ? snapshot : nothing
end

# `lLLM.list_models()` for another cache directory. `lLLM._usable` is not
# exported: lLLM has no `cache` argument for `list_models` (see section 16).
function _local_names(b::LocalBackend)
    b.models_dir === nothing && return lLLM.list_models()
    isdir(b.models_dir) || return String[]
    names = String[]
    for entry in readdir(b.models_dir)
        startswith(entry, "models--") || continue
        snapshots = joinpath(b.models_dir, entry, "snapshots")
        isdir(snapshots) || continue
        if any(s -> lLLM._usable(joinpath(snapshots, s)), readdir(snapshots))
            push!(names, replace(chopprefix(entry, "models--"), "--" => "/"))
        end
    end
    return sort!(names)
end

function _local_default_loader(b::LocalBackend, native::String, device::Symbol)
    dir = _local_dir(b, native)
    dir === nothing && throw(SLLMError(
        :not_found, "model `$native` is not in the cache"
    ))
    tokenizer = load_tokenizer(dir)
    try
        return (load_model(dir; device), tokenizer)
    catch err
        # `auto` takes the GPU when it can; a GPU that does not work is not
        # an error then.
        if b.device == "auto" && device == :metal && !(err isa InterruptException)
            @warn "local backend: the GPU did not load the model; using the CPU" exception = err
            return (load_model(dir; device = :cpu), tokenizer)
        end
        rethrow()
    end
end

function _local_device(b::LocalBackend)
    b.device == "cpu"   && return :cpu
    b.device == "metal" && return :metal
    loaded = Base.get_extension(lLLM, :lLLMMetalExt) !== nothing
    return loaded ? :metal : :cpu
end

# The model `native`, loaded once. Call with `b.gen_lock` held.
function _local_load!(b::LocalBackend, native::String)
    haskey(b.models, native) && return b.models[native]
    device = _local_device(b)
    model, tokenizer = if b.loader === nothing
        _local_default_loader(b, native, device)
    else
        b.loader(native, device)
    end
    config = model.config
    loaded = LocalLoaded(model, tokenizer, config.family, config.max_positions)
    b.models[native] = loaded
    return loaded
end

# Positions a conversation may fill: the model's, or `max_context` if less.
function _local_limit(b::LocalBackend, loaded::LocalLoaded)
    b.max_context === nothing && return loaded.limit
    return min(loaded.limit, b.max_context)
end

#______________________________________________________________________________
# AbstractBackend
#

function sLLM.list_models(b::LocalBackend)
    infos = ModelInfo[]
    for name in _local_names(b)
        window = nothing
        try
            dir    = _local_dir(b, name)
            window = load_config(dir).max_positions
            if b.max_context !== nothing
                window = min(window, b.max_context)
            end
        catch err
            err isa InterruptException && rethrow()
            @debug "local backend: no config for $name" exception = err
        end
        push!(infos, ModelInfo(
            id = "local/$name", backend = "local", native = name,
            display_name = name, context_window = window,
            efforts = collect(sLLM.EFFORTS)
        ))
    end
    return infos
end

function sLLM.check(b::LocalBackend)
    device  = _local_device(b)
    version = string("lLLM ", pkgversion(lLLM))
    if b.shut_down
        return BackendStatus(
            name = "local", available = false, version = version,
            message = "the local backend is shut down"
        )
    end
    names  = try
        _local_names(b)
    catch
        String[]
    end
    where_ = b.models_dir === nothing ? lLLM.hf_cache_dir() : b.models_dir
    gpu    = Base.get_extension(lLLM, :lLLMMetalExt) !== nothing
    if device == :metal && b.device == "metal" && !gpu
        return BackendStatus(
            name = "local", available = false, version = version,
            message = "device = \"metal\", but Metal.jl is not loaded"
        )
    end
    return BackendStatus(
        name = "local", available = true, version = version,
        logged_in = nothing,
        message = string(
            "device ", device, "; ", length(names), " model(s) in ", where_,
            "; ", round(b.memory_bytes / 1024^3; digits = 1),
            " GB for session caches"
        )
    )
end

function sLLM.shutdown!(b::LocalBackend)
    sessions = lock(b.lock) do
        b.shut_down = true
        copy(b.sessions)
    end
    for s in sessions
        close(s)
    end
    lock(b.gen_lock) do
        empty!(b.models)
    end
    return nothing
end
