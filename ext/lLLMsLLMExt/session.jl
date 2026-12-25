# LocalSession: a conversation on a LocalBackend, one message per `send!`.

"""
    LocalSession

A session of a `LocalBackend`. `messages` is the conversation as lLLM
`ChatMessage`s; `ctx` is the KV cache that holds its prompt (`nothing` until
the first turn, and again after the memory budget took it).
"""
mutable struct LocalSession <: sLLM.AbstractSession
    backend::LocalBackend
    spec::SessionSpec
    native::String
    messages::Vector{ChatMessage}
    tools::Vector{Tool}
    thinking::Bool
    ctx::Union{Nothing,Context}
    status::Symbol
    pending::Vector{ToolCallPart}
    lock::ReentrantLock
    task::Union{Nothing,Task}
    interrupted::Bool
    closing::Bool
    last_used::Int
end

#______________________________________________________________________________
# sLLM messages -> lLLM messages
#

_local_unsupported(what) = SLLMError(
    :invalid_request, "the local backend does not take $what"
)

# The text of the parts of one tool result or one message.
function _local_text(parts)
    io = IOBuffer()
    for p in parts
        p isa TextPart && print(io, p.text)
        p isa ImagePart && throw(_local_unsupported("images"))
    end
    return String(take!(io))
end

function _local_tool_message(p::ToolResultPart)
    text = _local_text(p.content)
    return ChatMessage(
        :tool, p.is_error ? "Error: " * text : text;
        tool_call_id = p.tool_call_id
    )
end

# Input to the model: tool results become `:tool` messages, then the text
# the user wrote becomes one `:user` message.
function _local_input(parts)
    out   = ChatMessage[]
    texts = String[]
    for p in parts
        if p isa ToolResultPart
            push!(out, _local_tool_message(p))
        elseif p isa TextPart
            push!(texts, p.text)
        elseif p isa ImagePart
            throw(_local_unsupported("images"))
        else
            throw(_local_unsupported("input of type $(nameof(typeof(p)))"))
        end
    end
    isempty(texts) || push!(out, ChatMessage(:user, join(texts, "\n\n")))
    return out
end

function _local_assistant(parts)
    text      = IOBuffer()
    reasoning = IOBuffer()
    calls     = ToolCall[]
    for p in parts
        if p isa TextPart
            print(text, p.text)
        elseif p isa ReasoningPart
            print(reasoning, p.text)
        elseif p isa ToolCallPart
            push!(calls, ToolCall(p.id, p.name, p.arguments))
        elseif p isa ImagePart
            throw(_local_unsupported("images"))
        end
    end
    return ChatMessage(
        :assistant, String(take!(text));
        reasoning = String(take!(reasoning)), tool_calls = calls
    )
end

function _local_history(history)
    out = ChatMessage[]
    for m in history
        if m.role == :assistant
            push!(out, _local_assistant(m.parts))
        else
            append!(out, _local_input(m.parts))
        end
    end
    return out
end

const _LOCAL_EMPTY_SCHEMA = Dict{String,Any}(
    "type" => "object", "properties" => Dict{String,Any}()
)

function _local_tool(t::ToolSpec)
    schema = t.parameters === nothing ? _LOCAL_EMPTY_SCHEMA : t.parameters
    return Tool(t.name, t.description, schema)
end

#______________________________________________________________________________
# Opening
#

# `effort` wins over the model's `thinking` option; `:minimal` is the lowest
# effort of sLLM and means no thinking.
function _local_thinking(spec::SessionSpec)
    if spec.effort !== nothing
        return spec.effort != :minimal
    end
    value = get(spec.options, "thinking", true)
    value isa Bool || throw(SLLMError(
        :invalid_request, "the model option `thinking` must be true or false"
    ))
    return value
end

function sLLM.open_session(b::LocalBackend, spec::SessionSpec)
    spec.mode == :provider || throw(_local_unsupported("agent mode"))
    thinking = _local_thinking(spec)
    messages = ChatMessage[]
    isempty(spec.system) || push!(messages, ChatMessage(:system, spec.system))
    append!(messages, _local_history(spec.history))
    s = LocalSession(
        b, spec, spec.model, messages, [_local_tool(t) for t in spec.tools],
        thinking, nothing, :idle, ToolCallPart[], ReentrantLock(), nothing,
        false, false, 0
    )
    lock(b.lock) do
        b.shut_down && throw(SLLMError(
            :backend_unavailable, "the local backend is shut down"
        ))
        push!(b.sessions, s)
    end
    return s
end

sLLM.status(s::LocalSession) = lock(() -> s.status, s.lock)
sLLM.pending_tool_calls(s::LocalSession) = lock(() -> copy(s.pending), s.lock)

#______________________________________________________________________________
# send!
#

function _local_check_results(s::LocalSession, parts)
    results = [p.tool_call_id for p in parts if p isa ToolResultPart]
    if s.status == :idle
        isempty(results) || throw(SLLMError(
            :invalid_request, "tool results sent, but no tool call is pending"
        ))
        return nothing
    end
    pending = [c.id for c in s.pending]
    absent  = setdiff(pending, results)
    isempty(absent) || throw(SLLMError(
        :invalid_request,
        "missing tool results for pending calls: $(join(absent, ", "))"
    ))
    unknown = setdiff(results, pending)
    isempty(unknown) || throw(SLLMError(
        :invalid_request,
        "tool results for unknown calls: $(join(unknown, ", "))"
    ))
    length(unique(results)) == length(results) || throw(SLLMError(
        :invalid_request, "a tool call has more than one result"
    ))
    if !all(p -> p isa ToolResultPart, parts)
        throw(SLLMError(
            :invalid_request, "only tool results may answer pending tool calls"
        ))
    end
    return nothing
end

function _local_check_options(o::TurnOptions)
    if o.temperature !== nothing && !(o.temperature >= 0)
        throw(SLLMError(:invalid_request, "`temperature` must not be negative"))
    end
    if o.top_p !== nothing && !(0 < o.top_p <= 1)
        throw(SLLMError(:invalid_request, "`top_p` must be in (0, 1]"))
    end
    if o.max_output_tokens !== nothing && o.max_output_tokens < 1
        throw(SLLMError(
            :invalid_request, "`max_output_tokens` must be at least 1"
        ))
    end
    if any(isempty, o.stop)
        throw(SLLMError(:invalid_request, "a stop string must not be empty"))
    end
    return nothing
end

function sLLM.send!(
            s::LocalSession, parts::AbstractVector;
            options::TurnOptions = TurnOptions()
        )
    parts = collect(ContentPart, parts)
    isempty(parts) && throw(SLLMError(:invalid_request, "no input"))
    _local_check_options(options)
    new = _local_input(parts)
    ch  = Channel{StreamEvent}(Inf)
    lock(s.lock) do
        st = s.status
        if st == :closed || st == :running
            throw(SLLMError(:invalid_request, "send! on a session that is $st"))
        end
        _local_check_results(s, parts)
        append!(s.messages, new)
        empty!(s.pending)
        s.status      = :running
        s.interrupted = false
        s.task        = Threads.@spawn _local_produce(s, ch, options)
    end
    return ch
end

_local_stopped(s::LocalSession) = s.interrupted || s.closing

# Wait for the one generation slot; false if the session was stopped first.
function _local_acquire!(s::LocalSession)
    gen = s.backend.gen_lock
    while !trylock(gen)
        _local_stopped(s) && return false
        sleep(0.005)
    end
    return true
end

#______________________________________________________________________________
# Parser events -> stream events
#

mutable struct _LocalEmitter
    ch::Channel{StreamEvent}
    started::Bool
    reasoning::Bool         # a reasoning block is open
    text::IOBuffer
    thought::IOBuffer
    calls::Vector{ToolCallPart}
end

_LocalEmitter(ch) = _LocalEmitter(
    ch, false, false, IOBuffer(), IOBuffer(), ToolCallPart[]
)

function _local_start!(e::_LocalEmitter, model::String)
    e.started && return nothing
    e.started = true
    put!(e.ch, MessageStart(new_id("msg_"), model))
    return nothing
end

function _local_end_reasoning!(e::_LocalEmitter)
    e.reasoning || return nothing
    e.reasoning = false
    put!(e.ch, ReasoningEnd(""))
    return nothing
end

function _local_emit!(e::_LocalEmitter, ev::TextEvent)
    isempty(ev.text) && return nothing
    _local_end_reasoning!(e)
    print(e.text, ev.text)
    put!(e.ch, TextDelta(ev.text))
    return nothing
end

function _local_emit!(e::_LocalEmitter, ev::ReasoningEvent)
    isempty(ev.text) && return nothing
    e.reasoning = true
    print(e.thought, ev.text)
    put!(e.ch, ReasoningDelta(ev.text))
    return nothing
end

function _local_emit!(e::_LocalEmitter, ev::ToolCallEvent)
    _local_end_reasoning!(e)
    call  = ev.call
    id    = isempty(call.id) ? new_id("call_") : call.id
    index = length(e.calls)
    args  = isempty(call.arguments) ? "{}" : call.arguments
    push!(e.calls, ToolCallPart(id, call.name, args))
    put!(e.ch, ToolCallStart(index, id, call.name))
    put!(e.ch, ToolCallDelta(index, args))
    put!(e.ch, ToolCallEnd(index))
    return nothing
end

function _local_emit!(e::_LocalEmitter, events)
    for ev in events
        _local_emit!(e, ev)
    end
    return nothing
end

#______________________________________________________________________________
# One message
#

function _local_sampling(base::SamplingParams, o::TurnOptions)
    return SamplingParams(
        temperature = something(o.temperature, base.temperature),
        top_k       = base.top_k,
        top_p       = something(o.top_p, base.top_p),
        min_p       = base.min_p
    )
end

_local_stop_reason(finish::Symbol) = (
    finish == :length        ? :max_tokens :
    finish == :stop_sequence ? :stop_sequence : :end_turn
)

function _local_error(err)
    err isa SLLMError && return err
    return SLLMError(
        :backend_error, "the local model failed";
        detail = sprint(showerror, err)
    )
end

# The task of one `send!`.
function _local_produce(
            s::LocalSession, ch::Channel{StreamEvent}, o::TurnOptions
        )
    _local_turn(s, ch, o)
    return nothing
end

# The status is final before the channel closes.
function _local_turn(
            s::LocalSession, ch::Channel{StreamEvent}, o::TurnOptions
        )
    b     = s.backend
    e     = _LocalEmitter(ch)
    final = :closed
    held  = false
    try
        held = _local_acquire!(s)
        if !held
            _local_start!(e, s.native)
            if s.closing
                put!(ch, StreamError(
                    SLLMError(:backend_error, "the session was closed")
                ))
            else
                put!(ch, MessageEnd(:interrupted, Usage()))
                final = :idle
            end
            return nothing
        end
        final = _local_generate!(s, e, o)
    catch err
        # A consumer that closed the channel stops the turn.
        if !(err isa InvalidStateException) && isopen(ch)
            @debug "local session: generation failed" exception = err
            try
                _local_start!(e, s.native)
                put!(ch, StreamError(_local_error(err)))
            catch
            end
        end
        final = :closed
    finally
        held && unlock(b.gen_lock)
        lock(s.lock) do
            s.status = s.closing ? :closed : final
            if s.status == :awaiting_tools
                append!(s.pending, e.calls)
            end
            s.last_used = lock(() -> (b.tick += 1), b.lock)
        end
        # before the channel closes, so a reader that saw the end of the
        # stream sees the budget enforced
        _local_enforce_budget!(b)
        close(ch)
    end
    return nothing
end

# Runs with the generation slot. Returns the session's next status.
function _local_generate!(s::LocalSession, e::_LocalEmitter, o::TurnOptions)
    b      = s.backend
    loaded = _local_load!(b, s.native)
    limit  = _local_limit(b, loaded)
    tok    = loaded.tokenizer
    tools  = o.tool_choice.mode == :none ? Tool[] : s.tools
    text   = render_prompt(
        loaded.family, s.messages, tools; thinking = s.thinking
    )
    prompt = encode(tok, text)
    if length(prompt) > limit
        throw(SLLMError(
            :invalid_request,
            "the prompt has $(length(prompt)) tokens; the limit is $limit"
        ))
    end
    ctx = s.ctx
    if ctx === nothing
        ctx = Context(loaded.model; capacity = min(limit, 1024))
        s.ctx = ctx
    end
    room      = limit - length(prompt)
    wanted    = something(o.max_output_tokens, room)
    sampling  = _local_sampling(loaded.model.config.sampling, o)
    rng       = o.seed === nothing ? Xoshiro() : Xoshiro(o.seed)
    parser    = StreamParser(loaded.family)
    stopped() = _local_stopped(s) || !isopen(e.ch)

    _local_start!(e, s.native)
    result = generate(
        ctx, tok, prompt;
        max_tokens = min(wanted, room), sampling, rng, stop = o.stop,
        on_text = piece -> _local_emit!(e, feed!(parser, piece)),
        should_stop = stopped
    )
    if result.finish == :interrupted
        _local_commit!(s, e)
        if s.closing
            put!(e.ch, StreamError(
                SLLMError(:backend_error, "the session was closed")
            ))
            return :closed
        end
        _local_end_reasoning!(e)
        put!(e.ch, MessageEnd(:interrupted, Usage()))
        return :idle
    end
    _local_emit!(e, finish!(parser))
    _local_end_reasoning!(e)
    _local_commit!(s, e)
    usage = Usage(
        input_tokens      = result.prompt_tokens - result.cached_tokens,
        cache_read_tokens = result.cached_tokens,
        output_tokens     = length(result.tokens)
    )
    if isempty(e.calls)
        put!(e.ch, MessageEnd(_local_stop_reason(result.finish), usage))
        return :idle
    end
    put!(e.ch, MessageEnd(:tool_use, usage))
    return :awaiting_tools
end

# The assistant message, as the client saw it, joins the conversation.
function _local_commit!(s::LocalSession, e::_LocalEmitter)
    calls = [ToolCall(c.id, c.name, c.arguments) for c in e.calls]
    push!(s.messages, ChatMessage(
        :assistant, String(take!(e.text));
        reasoning = String(take!(e.thought)), tool_calls = calls
    ))
    return nothing
end

#______________________________________________________________________________
# interrupt!, close, memory
#

function sLLM.interrupt!(s::LocalSession)
    task = lock(s.lock) do
        s.status == :running || return nothing
        s.interrupted = true
        s.task
    end
    task === nothing || wait(task)
    return nothing
end

function Base.close(s::LocalSession)
    b    = s.backend
    task = lock(s.lock) do
        s.status == :closed && return :done
        s.closing = true
        s.task
    end
    task === :done && return nothing
    task === nothing || wait(task)
    lock(s.lock) do
        s.status = :closed
        empty!(s.pending)
        _local_drop_cache!(s)
    end
    lock(b.lock) do
        filter!(x -> x !== s, b.sessions)
    end
    return nothing
end

# Call with `s.lock` held and no turn running. The memory is given back at
# once: on the GPU the garbage collector would keep it for a long time.
function _local_drop_cache!(s::LocalSession)
    ctx   = s.ctx
    s.ctx = nothing
    ctx === nothing || release!(ctx)
    return nothing
end

_local_cache_bytes(::Nothing) = 0
function _local_cache_bytes(ctx::Context)
    return sum(sizeof, ctx.cache.k; init = 0) +
        sum(sizeof, ctx.cache.v; init = 0)
end

# Over the budget, the least recently used sessions that are not running
# lose their caches. A running session keeps its own, so a single session
# may exceed the budget.
function _local_enforce_budget!(b::LocalBackend)
    sessions = lock(() -> copy(b.sessions), b.lock)
    total    = sum(s -> _local_cache_bytes(s.ctx), sessions; init = 0)
    total <= b.memory_bytes && return nothing
    held = filter(s -> s.ctx !== nothing && s.status != :running, sessions)
    sort!(held; by = s -> s.last_used)
    for s in held
        total <= b.memory_bytes && break
        lock(s.lock) do
            if s.status != :running && s.ctx !== nothing
                total -= _local_cache_bytes(s.ctx)
                _local_drop_cache!(s)
            end
        end
    end
    return nothing
end
