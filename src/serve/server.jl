# The server: requests, the queue for the GPU, sessions, the memory budget.
# The contract is docs/protocol.md and docs/architecture.md, section 17.

# A model that is loaded, shared by all sessions.
struct _Loaded
    model::Any
    tokenizer::Any
    family::Symbol
    limit::Int          # positions of the model, before `max_context`
end

# The name of a KV cache. `ctx` is nothing when it was never made or was
# taken for the memory budget.
mutable struct _SessionState
    ctx::Union{Nothing,Context}
    loaded::Union{Nothing,_Loaded}
    last_used::Int
end

mutable struct _Request
    id::String
    params::_GenerateParams
    cancelled::Threads.Atomic{Bool}
end

# What outlives a connection: the options and the models that are loaded.
mutable struct _Shared
    device::Symbol                  # where models are loaded now
    auto::Bool                      # `device` may fall back to the CPU
    memory_bytes::Int
    max_context::Union{Nothing,Int}
    models_dir::String
    loader::Any
    gpu_bytes::Any
    models::Dict{String,_Loaded}
    calls::Threads.Atomic{Int}
    nonce::String
end

# The state of one connection: its requests, sessions and their caches.
# `state` is a condition variable and its lock: it guards everything below
# it, and `wait(state)` is how a request waits for its turn. `out_lock`
# makes every output line whole.
mutable struct _Server
    shared::_Shared
    output::IO
    out_lock::ReentrantLock
    broken::Bool                    # the output is gone
    state::Threads.Condition
    sessions::Dict{String,_SessionState}
    busy::Set{String}               # sessions with an unfinished generate
    requests::Dict{String,_Request} # unfinished generate requests
    queue::Vector{_Request}         # waiting, in the order of arrival
    running::Union{Nothing,_Request}
    tasks::Vector{Task}
    tick::Int
    stopping::Bool
end

function _Server(shared::_Shared, output::IO)
    return _Server(
        shared, output, ReentrantLock(), false, Threads.Condition(),
        Dict{String,_SessionState}(), Set{String}(), Dict{String,_Request}(),
        _Request[], nothing, Task[], 0, false
    )
end

const _PROTOCOL = 1

_version() = string(pkgversion(lLLM))

function _emit!(srv::_Server, obj)
    line = _wire(obj)
    lock(srv.out_lock) do
        srv.broken && return nothing
        try
            write(srv.output, line)
            flush(srv.output)
        catch err
            err isa InterruptException && rethrow()
            srv.broken = true
        end
    end
    return nothing
end

function _metal_loaded()
    return Base.get_extension(lLLM, :lLLMMetalExt) !== nothing
end

#______________________________________________________________________________
# Models
#

# Loads the model `native` from the cache, or returns nothing when it is not
# there. `auto` takes the GPU when it can; a GPU that does not work is not
# an error then, and later models go to the CPU directly.
function _load_from_disk(srv::_Server, native::String)
    dir = try
        model_dir(native; cache = srv.shared.models_dir)
    catch err
        err isa ArgumentError || rethrow()
        throw(_bad("invalid model name: $(err.msg)"))
    end
    dir === nothing && return nothing
    tokenizer = load_tokenizer(dir)
    try
        return (load_model(dir; device = srv.shared.device), tokenizer)
    catch err
        if srv.shared.auto && srv.shared.device == :metal && !(err isa InterruptException)
            @warn "the GPU did not load the model; using the CPU" exception = err
            srv.shared.device = :cpu
            return (load_model(dir; device = :cpu), tokenizer)
        end
        rethrow()
    end
end

# The model `native`, loaded once. Called with the GPU turn.
function _load!(srv::_Server, native::String)
    loaded = lock(() -> get(srv.shared.models, native, nothing), srv.state)
    loaded === nothing || return loaded
    found = if srv.shared.loader === nothing
        _load_from_disk(srv, native)
    else
        srv.shared.loader(native, srv.shared.device)
    end
    found === nothing && throw(_ServeError(
        :not_found, "model `$native` is not in the cache"
    ))
    model, tokenizer = found
    config = model.config
    loaded = _Loaded(model, tokenizer, config.family, config.max_positions)
    lock(srv.state) do
        srv.shared.models[native] = loaded
    end
    return loaded
end

# Positions a conversation may fill: the model's, or `max_context` if less.
function _limit(srv::_Server, loaded::_Loaded)
    srv.shared.max_context === nothing && return loaded.limit
    return min(loaded.limit, srv.shared.max_context)
end

#______________________________________________________________________________
# Sessions and the memory budget
#

_cache_bytes(::Nothing) = 0
function _cache_bytes(ctx::Context)
    return sum(sizeof, ctx.cache.k; init = 0) +
        sum(sizeof, ctx.cache.v; init = 0)
end

# Give the cache back at once: on the GPU the garbage collector would keep
# it for a long time.
function _drop_cache!(st::_SessionState)
    ctx    = st.ctx
    st.ctx = nothing
    ctx === nothing || release!(ctx)
    return nothing
end

# Call with `srv.state` held. Over the budget, the sessions that are not
# generating lose their caches, the least recently used first. `keep`, the
# session that has just run, is the most recently used and keeps its own,
# so a single long conversation may exceed the budget alone and still
# reuse its cache.
function _enforce_budget!(srv::_Server, keep)
    total = sum(st -> _cache_bytes(st.ctx), values(srv.sessions); init = 0)
    total <= srv.shared.memory_bytes && return nothing
    running = srv.running === nothing ? nothing : srv.running.params.session
    victims = [
        (name, st) for (name, st) in srv.sessions
        if st.ctx !== nothing && name != running && name != keep
    ]
    sort!(victims; by = v -> v[2].last_used)
    for (name, st) in victims
        total <= srv.shared.memory_bytes && break
        total -= _cache_bytes(st.ctx)
        _drop_cache!(st)
        delete!(srv.sessions, name)
    end
    return nothing
end

# The context for this request: the session's cache if it has one for this
# model, else a new one. Without a session it is a new one that the request
# releases itself.
function _context!(srv::_Server, req::_Request, loaded::_Loaded, limit::Int)
    name = req.params.session
    if name !== nothing
        ctx = lock(srv.state) do
            st = get(srv.sessions, name, nothing)
            st === nothing && return nothing
            if st.ctx !== nothing && st.loaded !== loaded
                _drop_cache!(st)
            end
            return st.ctx
        end
        ctx === nothing || return ctx
    end
    ctx = Context(loaded.model; capacity = min(limit, 1024))
    name === nothing && return ctx
    lock(srv.state) do
        st = get!(srv.sessions, name) do
            _SessionState(nothing, nothing, srv.tick)
        end
        st.ctx    = ctx
        st.loaded = loaded
    end
    return ctx
end

#______________________________________________________________________________
# One generate request
#

# Waits for the one generation slot, in the order of arrival. False when the
# request was cancelled first.
function _await_turn!(srv::_Server, req::_Request)
    lock(srv.state) do
        while !req.cancelled[] &&
                !(srv.running === nothing && srv.queue[1] === req)
            wait(srv.state)
        end
        if req.cancelled[]
            filter!(r -> r !== req, srv.queue)
            notify(srv.state; all = true)
            return false
        end
        popfirst!(srv.queue)
        srv.running = req
        return true
    end
end

function _new_call_id!(srv::_Server)
    n = Threads.atomic_add!(srv.shared.calls, 1) + 1
    return string("call_", srv.shared.nonce, "_", n)
end

# What goes to the client while a turn runs.
mutable struct _Stream
    srv::_Server
    id::String
    calls::Int
end

function _piece!(s::_Stream, event, text)
    isempty(text) && return nothing
    _emit!(s.srv, _obj("id" => s.id, "event" => event, "text" => text))
    return nothing
end

_forward!(s::_Stream, ev::TextEvent)      = _piece!(s, "text", ev.text)
_forward!(s::_Stream, ev::ReasoningEvent) = _piece!(s, "reasoning", ev.text)

function _forward!(s::_Stream, ev::ToolCallEvent)
    call = ev.call
    s.calls += 1
    _emit!(s.srv, _obj(
        "id"        => s.id,
        "event"     => "tool_call",
        "call_id"   => isempty(call.id) ? _new_call_id!(s.srv) : call.id,
        "name"      => call.name,
        "arguments" => isempty(call.arguments) ? "{}" : call.arguments
    ))
    return nothing
end

function _forward!(s::_Stream, events)
    for ev in events
        _forward!(s, ev)
    end
    return nothing
end

function _end_line(id, finish, prompt, cached, output)
    return _obj(
        "id" => id, "event" => "end", "finish" => finish,
        "usage" => _obj(
            "prompt_tokens" => prompt, "cached_tokens" => cached,
            "output_tokens" => output
        )
    )
end

function _sampling(base::SamplingParams, p::_GenerateParams)
    return SamplingParams(
        temperature = something(p.temperature, base.temperature),
        top_k       = base.top_k,
        top_p       = something(p.top_p, base.top_p),
        min_p       = base.min_p
    )
end

function _finish_name(finish::Symbol, calls::Int)
    finish == :stop && return calls > 0 ? "tool_calls" : "stop"
    return String(finish)
end

# Runs with the generation slot. Returns the terminal line.
function _turn!(srv::_Server, req::_Request)
    p      = req.params
    loaded = _load!(srv, p.model)
    limit  = _limit(srv, loaded)
    text   = try
        render_prompt(loaded.family, p.messages, p.tools; thinking = p.thinking)
    catch err
        err isa ArgumentError || rethrow()
        throw(_bad("the messages cannot be rendered: $(err.msg)"))
    end
    prompt = encode(loaded.tokenizer, text)
    if length(prompt) > limit
        throw(_bad(
            "the prompt has $(length(prompt)) tokens; the limit is $limit"
        ))
    end
    ctx = _context!(srv, req, loaded, limit)
    try
        return _run!(srv, req, loaded, ctx, prompt, limit)
    finally
        p.session === nothing && release!(ctx)
    end
end

const _PREFILL_CHUNK = 512

function _run!(srv, req, loaded, ctx, prompt, limit)
    p      = req.params
    id     = req.id
    n      = length(prompt)
    # one token of a fully cached prompt is run again, so it is not "cached"
    cached = min(_common_prefix(prompt, ctx.tokens), n - 1)
    stopped() = req.cancelled[] || srv.broken
    _emit!(srv, _obj("id" => id, "event" => "start", "prompt_tokens" => n))

    # The prefill goes in pieces, so that a cancel does not wait for a
    # long prompt; the pieces are the chunks `prefill!` would make.
    done = cached
    while n - done > _PREFILL_CHUNK && !stopped()
        done += _PREFILL_CHUNK
        prefill!(ctx, view(prompt, 1:done))
    end
    stopped() && return _end_line(id, "interrupted", n, cached, 0)

    room   = limit - n
    wanted = something(p.max_tokens, room)
    stream = _Stream(srv, id, 0)
    parser = StreamParser(loaded.family)
    result = generate(
        ctx, loaded.tokenizer, prompt;
        max_tokens  = min(wanted, room),
        sampling    = _sampling(loaded.model.config.sampling, p),
        rng         = p.seed === nothing ? Random.Xoshiro() :
            Random.Xoshiro(p.seed),
        stop        = p.stop,
        on_text     = piece -> _forward!(stream, feed!(parser, piece)),
        should_stop = stopped
    )
    output = length(result.tokens)
    if result.finish == :interrupted
        return _end_line(id, "interrupted", n, cached, output)
    end
    _forward!(stream, finish!(parser))
    finish = _finish_name(result.finish, stream.calls)
    return _end_line(id, finish, n, cached, output)
end

function _failure(id, err)
    err isa _ServeError && return _error_line(id, err)
    if err isa InterruptException
        rethrow()
    end
    return _error_line(id, _ServeError(:backend_error, sprint(showerror, err)))
end

# The task of one generate request. Exactly one terminal line, written after
# the request is out of the books: a client that has read it may send the
# next request of the same session at once.
function _generate_task(srv::_Server, req::_Request)
    held     = false
    terminal = nothing
    try
        held = _await_turn!(srv, req)
        terminal = held ? _turn!(srv, req) :
            _end_line(req.id, "interrupted", 0, 0, 0)
    catch err
        if !(err isa _ServeError)
            @warn "generate failed" exception = (err, catch_backtrace())
        end
        terminal = _failure(req.id, err)
        _forget_session!(srv, req)
    finally
        _finished!(srv, req, held)
    end
    _emit!(srv, terminal)
    return nothing
end

# After an error the session's cache is not trusted.
function _forget_session!(srv::_Server, req::_Request)
    name = req.params.session
    name === nothing && return nothing
    lock(srv.state) do
        st = pop!(srv.sessions, name, nothing)
        st === nothing || _drop_cache!(st)
    end
    return nothing
end

function _finished!(srv::_Server, req::_Request, held::Bool)
    name = req.params.session
    lock(srv.state) do
        held && (srv.running = nothing)
        delete!(srv.requests, req.id)
        if name !== nothing
            delete!(srv.busy, name)
            st = get(srv.sessions, name, nothing)
            if st !== nothing
                st.last_used = (srv.tick += 1)
            end
        end
        _enforce_budget!(srv, name)
        notify(srv.state; all = true)
    end
    return nothing
end

#______________________________________________________________________________
# The other requests
#

function _models_result(srv::_Server)
    names  = list_models(srv.shared.models_dir)
    loaded = lock(() -> collect(keys(srv.shared.models)), srv.state)
    entries = [
        _obj(
            "name"           => name,
            "context_window" => _context_window(
                srv.shared.models_dir, srv.shared.max_context, name
            ),
            "loaded"         => name in loaded
        ) for name in names
    ]
    return entries
end

# nothing when the model's configuration cannot be read.
function _context_window(cache, max_context, name::AbstractString)
    return try
        dir    = model_dir(name; cache)
        window = load_config(dir).max_positions
        max_context === nothing ? window : min(window, max_context)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
end

function _status_result(srv::_Server, id)
    device, loaded, sessions, bytes, running, waiting = lock(srv.state) do
        held = [st for st in values(srv.sessions) if st.ctx !== nothing]
        (
            srv.shared.device, sort!(collect(keys(srv.shared.models))),
            length(held),
            sum(st -> _cache_bytes(st.ctx), held; init = 0),
            srv.running === nothing ? 0 : 1, length(srv.queue)
        )
    end
    gpu = nothing
    if device == :metal && srv.shared.gpu_bytes !== nothing
        gpu = try
            Int(srv.shared.gpu_bytes())
        catch err
            err isa InterruptException && rethrow()
            nothing
        end
    end
    return _obj(
        "id" => id, "event" => "result", "device" => String(device),
        "loaded" => loaded, "sessions" => sessions, "cache_bytes" => bytes,
        "budget_bytes" => srv.shared.memory_bytes, "gpu_bytes" => gpu,
        "running" => running, "waiting" => waiting
    )
end

function _cancel!(srv::_Server, target)
    return lock(srv.state) do
        req = get(srv.requests, target, nothing)
        req === nothing && return false
        req.cancelled[] = true
        notify(srv.state; all = true)
        return true
    end
end

function _release!(srv::_Server, name::String)
    lock(srv.state) do
        name in srv.busy && throw(_bad(
            "session `$name` has an unfinished generate; cancel it first"
        ))
        st = pop!(srv.sessions, name, nothing)
        st === nothing || _drop_cache!(st)
    end
    return nothing
end

function _start_generate!(srv::_Server, id::String, params::_GenerateParams)
    req = _Request(id, params, Threads.Atomic{Bool}(false))
    lock(srv.state) do
        srv.stopping && throw(_bad("the server is shutting down"))
        haskey(srv.requests, id) && throw(_bad("the id `$id` is in use"))
        name = params.session
        if name !== nothing && name in srv.busy
            throw(_bad("session `$name` has an unfinished generate"))
        end
        name === nothing || push!(srv.busy, name)
        srv.requests[id] = req
        push!(srv.queue, req)
        filter!(!istaskdone, srv.tasks)
        push!(srv.tasks, Threads.@spawn _generate_task(srv, req))
    end
    return nothing
end

#______________________________________________________________________________
# The reader
#

function _handle!(srv::_Server, line::AbstractString)
    obj = try
        JSON.parse(line)
    catch err
        err isa InterruptException && rethrow()
        nothing
    end
    if !(obj isa AbstractDict)
        _emit!(srv, _error_line(nothing, _bad("not a JSON object")))
        return true
    end
    id = get(obj, "id", nothing)
    if !(id isa AbstractString)
        _emit!(srv, _error_line(nothing, _bad(
            "`id` is required and must be a string"
        )))
        return true
    end
    id = String(id)
    try
        return _dispatch!(srv, id, obj)
    catch err
        err isa InterruptException && rethrow()
        err isa _ServeError || @warn "request failed" exception = (
            err, catch_backtrace()
        )
        _emit!(srv, _failure(id, err))
        return true
    end
end

# False after `shutdown`.
function _dispatch!(srv::_Server, id::String, o)
    op = get(o, "op", nothing)
    op isa AbstractString || throw(_bad("`op` is required and must be a string"))
    if op == "generate"
        _start_generate!(srv, id, _parse_generate(o))
    elseif op == "models"
        _emit!(srv, _obj(
            "id" => id, "event" => "result", "models" => _models_result(srv)
        ))
    elseif op == "status"
        _emit!(srv, _status_result(srv, id))
    elseif op == "cancel"
        target = _required_string(o, "target")
        found  = _cancel!(srv, target)
        _emit!(srv, _obj("id" => id, "event" => "result", "found" => found))
    elseif op == "release"
        _release!(srv, _required_string(o, "session"))
        _emit!(srv, _obj("id" => id, "event" => "result"))
    elseif op == "shutdown"
        _stop!(srv)
        _emit!(srv, _obj("id" => id, "event" => "result"))
        return false
    else
        throw(_bad("unknown op `$op`"))
    end
    return true
end

# Stops every generation (each stream ends as interrupted) and waits for
# the tasks to finish.
function _stop!(srv::_Server)
    tasks = lock(srv.state) do
        srv.stopping = true
        for req in values(srv.requests)
            req.cancelled[] = true
        end
        notify(srv.state; all = true)
        copy(srv.tasks)
    end
    foreach(wait, tasks)
    return nothing
end

# True when the loop ended by a `shutdown` request, false when the input
# ended or broke.
function _read_loop(srv::_Server, input::IO)
    try
        while !eof(input)
            line = readline(input)
            _handle!(srv, line) || return true
        end
    catch err
        err isa Base.IOError || rethrow()
    end
    return false
end

# Drop every cache, and the models too if `models`, so that the GPU memory
# comes back.
function _free_all!(srv::_Server; models::Bool = true)
    lock(srv.state) do
        for st in values(srv.sessions)
            _drop_cache!(st)
        end
        empty!(srv.sessions)
        models && empty!(srv.shared.models)
    end
    GC.gc()
    return nothing
end

# One connection: `ready`, then requests until `shutdown` or the end of the
# input. Every generation has ended, and every cache is freed, when it
# returns (the models stay unless `models`). True after `shutdown`.
function _serve_stream!(
            shared::_Shared, input::IO, output::IO; models::Bool = true
        )
    srv = _Server(shared, output)
    _emit!(srv, _obj(
        "event" => "ready", "protocol" => _PROTOCOL, "version" => _version(),
        "device" => String(shared.device), "pid" => getpid()
    ))
    # An interactive thread, when there is one, so that no generation can
    # keep the reader from answering `status` and `cancel`.
    pool   = Threads.nthreads(:interactive) > 0 ? :interactive : :default
    reader = Threads.@spawn pool _read_loop(srv, input)
    try
        return fetch(reader)
    finally
        _stop!(srv)
        _free_all!(srv; models)
    end
end

function _shared(
            device, memory_gb, max_context, models_dir, loader, gpu_bytes
        )
    device = String(device)
    device in ("auto", "metal", "cpu") || throw(ArgumentError(
        "`device` must be auto, metal or cpu, got `$device`"
    ))
    (isfinite(memory_gb) && memory_gb > 0) || throw(ArgumentError(
        "`memory_gb` must be positive"
    ))
    if max_context !== nothing && max_context < 1
        throw(ArgumentError("`max_context` must be positive"))
    end
    if device == "metal" && loader === nothing && !_metal_loaded()
        throw(ArgumentError("device metal needs Metal.jl, which is not loaded"))
    end
    actual = device == "cpu" ? :cpu :
        device == "metal" ? :metal : _metal_loaded() ? :metal : :cpu
    return _Shared(
        actual, device == "auto", round(Int, memory_gb * 1024^3),
        max_context === nothing ? nothing : Int(max_context),
        String(models_dir), loader, gpu_bytes, Dict{String,_Loaded}(),
        Threads.Atomic{Int}(0), string(rand(UInt32); base = 16, pad = 8)
    )
end

"""
    serve(input::IO, output::IO; device = "auto", memory_gb = 8,
        max_context = nothing, models_dir = hf_cache_dir(),
        loader = nothing, gpu_bytes = nothing)

Speak the `lllm serve` protocol (`docs/protocol.md`) on two streams: read
requests, one JSON object per line, from `input` and write the answers to
`output`. Returns when `input` ends or after a `shutdown` request, once every
running stream has ended as `"interrupted"` and the caches and models are
dropped.

- `device`: `"auto"` (the GPU when Metal.jl is loaded, and the CPU when it
  does not load the model), `"metal"` or `"cpu"`.
- `memory_gb`: the budget for the KV caches of all sessions.
- `max_context`: a limit of tokens for prompt plus answer, below the model's.
- `models_dir`: the Hugging Face cache directory that models are found in.
- `loader(name, device) -> (model, tokenizer)` or `nothing` for a model
  that is not there replaces loading from `models_dir`; tests use it to serve
  stand-in models.
- `gpu_bytes()`: the bytes the GPU has allocated for this process, for
  `status`.
"""
function serve(
            input::IO, output::IO;
            device::Union{AbstractString,Symbol} = "auto",
            memory_gb::Real                      = 8,
            max_context::Union{Nothing,Integer}  = nothing,
            models_dir::AbstractString           = hf_cache_dir(),
            loader                               = nothing,
            gpu_bytes                            = nothing
        )
    shared = _shared(
        device, memory_gb, max_context, models_dir, loader, gpu_bytes
    )
    _serve_stream!(shared, input, output)
    return nothing
end

"""
    serve_connect(path; interval = 1.0, device = "auto", memory_gb = 8,
        max_context = nothing, models_dir = hf_cache_dir(),
        loader = nothing, gpu_bytes = nothing)

Speak the protocol on the Unix domain socket at `path`, where a client
listens (`docs/protocol.md`, section 9). While nobody listens it tries again
every `interval` seconds and says so once on standard error. When a
connection ends without `shutdown`, every generation is stopped, every
session's cache is freed, the loaded models stay, and it connects again.
Returns after a `shutdown` request. The other keywords are those of
[`serve`](@ref).
"""
function serve_connect(
            path::AbstractString;
            interval::Real                       = 1.0,
            device::Union{AbstractString,Symbol} = "auto",
            memory_gb::Real                      = 8,
            max_context::Union{Nothing,Integer}  = nothing,
            models_dir::AbstractString           = hf_cache_dir(),
            loader                               = nothing,
            gpu_bytes                            = nothing
        )
    shared = _shared(
        device, memory_gb, max_context, models_dir, loader, gpu_bytes
    )
    told = false
    while true
        sock = try
            Sockets.connect(String(path))
        catch err
            err isa Base.IOError || rethrow()
            if !told
                println(
                    stderr, "lllm: nobody listens at ", path,
                    "; trying again every second"
                )
                told = true
            end
            sleep(interval)
            continue
        end
        told = false
        println(stderr, "lllm: connected")
        done = try
            _serve_stream!(shared, sock, sock; models = false)
        finally
            close(sock)
        end
        if done
            empty!(shared.models)
            GC.gc()
            return nothing
        end
        println(stderr, "lllm: the connection ended; connecting again")
    end
end
