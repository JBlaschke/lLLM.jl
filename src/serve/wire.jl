# The lines of the protocol: errors, output lines, request validation.
# The contract is docs/protocol.md and docs/architecture.md, section 17.

# An error that ends one request with an `error` line. `kind` is one of the
# protocol's: :invalid_request, :not_found, :backend_error.
struct _ServeError <: Exception
    kind::Symbol
    message::String
end

_bad(message) = _ServeError(:invalid_request, message)

const _Obj = JSON.Object{String,Any}

_obj(pairs::Pair...) = _Obj(pairs...)

# One output line. U+2028 and U+2029 are written as escapes: they are legal
# raw in JSON, but some readers split lines at them.
function _wire(obj)
    line = JSON.json(obj)
    line = replace(line, "\u2028" => "\\u2028", "\u2029" => "\\u2029")
    return line * "\n"
end

function _error_line(id, err::_ServeError)
    return _obj(
        "id" => id, "event" => "error",
        "kind" => String(err.kind), "message" => err.message
    )
end

#______________________________________________________________________________
# Request members
#

_is_int(v)  = v isa Integer && !(v isa Bool)
_is_real(v) = v isa Real && !(v isa Bool)

# The member `key` of `o`, or `default` when it is absent or null.
function _member(o, key, ok, what, default = nothing)
    v = get(o, key, nothing)
    v === nothing && return default
    ok(v) || throw(_bad("`$key` must be $what"))
    return v
end

_string(o, key, default = nothing) = _member(
    o, key, v -> v isa AbstractString, "a string", default
)

function _required_string(o, key)
    v = _string(o, key)
    (v === nothing || isempty(v)) && throw(_bad(
        "`$key` is required and must be a non-empty string"
    ))
    return String(v)
end

struct _GenerateParams
    session::Union{Nothing,String}
    model::String
    messages::Vector{ChatMessage}
    tools::Vector{Tool}
    thinking::Bool
    max_tokens::Union{Nothing,Int}
    temperature::Union{Nothing,Float64}
    top_p::Union{Nothing,Float64}
    seed::Union{Nothing,Int}
    stop::Vector{String}
end

const _ROLES = Dict(
    "system" => :system, "user" => :user,
    "assistant" => :assistant, "tool" => :tool
)

function _tool_call(c, where_)
    c isa AbstractDict || throw(_bad("$where_ must be an object"))
    id   = _string(c, "id", "")
    name = _string(c, "name")
    args = _string(c, "arguments", "{}")
    (name === nothing || isempty(name)) && throw(_bad(
        "$where_ needs a `name`"
    ))
    return ToolCall(String(id), String(name), String(args))
end

function _message(m, i)
    where_ = "messages[$i]"
    m isa AbstractDict || throw(_bad("$where_ must be an object"))
    role = get(m, "role", nothing)
    haskey(_ROLES, role) || throw(_bad(
        "$where_: `role` must be system, user, assistant or tool"
    ))
    role == "system" && i != 1 && throw(_bad(
        "$where_: a system message must come first"
    ))
    assistant = role == "assistant"
    content   = get(m, "content", nothing)
    if content === nothing && assistant
        content = ""
    end
    content isa AbstractString || throw(_bad(
        "$where_: `content` must be a string"
    ))
    if !assistant
        for key in ("reasoning", "tool_calls")
            get(m, key, nothing) === nothing || throw(_bad(
                "$where_: only an assistant message has `$key`"
            ))
        end
    end
    reasoning = String(_string(m, "reasoning", ""))
    raw_calls = _member(
        m, "tool_calls", v -> v isa AbstractVector, "an array", []
    )
    calls = [
        _tool_call(c, "$where_.tool_calls[$j]")
        for (j, c) in enumerate(raw_calls)
    ]
    call_id = ""
    if role == "tool"
        call_id = _string(m, "tool_call_id")
        call_id === nothing && throw(_bad(
            "$where_: a tool message needs `tool_call_id`"
        ))
    end
    return ChatMessage(
        _ROLES[role], String(content);
        reasoning, tool_calls = calls, tool_call_id = String(call_id)
    )
end

const _NO_ARGUMENTS = _Obj("type" => "object", "properties" => _Obj())

function _tool(t, i)
    where_ = "tools[$i]"
    t isa AbstractDict || throw(_bad("$where_ must be an object"))
    name = _string(t, "name")
    (name === nothing || isempty(name)) && throw(_bad(
        "$where_ needs a `name`"
    ))
    description = String(_string(t, "description", ""))
    parameters  = _member(
        t, "parameters", v -> v isa AbstractDict, "an object", _NO_ARGUMENTS
    )
    return Tool(String(name), description, parameters)
end

function _parse_generate(o)
    model = _required_string(o, "model")
    raw   = get(o, "messages", nothing)
    (raw isa AbstractVector && !isempty(raw)) || throw(_bad(
        "`messages` is required and must be a non-empty array"
    ))
    messages = [_message(m, i) for (i, m) in enumerate(raw)]
    raw_tools = _member(
        o, "tools", v -> v isa AbstractVector, "an array", []
    )
    tools    = [_tool(t, i) for (i, t) in enumerate(raw_tools)]
    session  = _string(o, "session")
    if session !== nothing && isempty(session)
        throw(_bad("`session` must not be empty"))
    end
    thinking = _member(o, "thinking", v -> v isa Bool, "true or false", true)
    max_tokens = _member(
        o, "max_tokens", v -> _is_int(v) && v >= 1, "an integer, at least 1"
    )
    temperature = _member(
        o, "temperature", v -> _is_real(v) && isfinite(v) && v >= 0,
        "a number, not negative"
    )
    top_p = _member(
        o, "top_p", v -> _is_real(v) && 0 < v <= 1,
        "a number above 0 and at most 1"
    )
    seed = _member(
        o, "seed", v -> _is_int(v) && typemin(Int) <= v <= typemax(Int),
        "an integer"
    )
    stop = _member(
        o, "stop",
        v -> v isa AbstractVector &&
            all(s -> s isa AbstractString && !isempty(s), v),
        "an array of non-empty strings", String[]
    )
    return _GenerateParams(
        session === nothing ? nothing : String(session), model, messages,
        tools, thinking,
        max_tokens === nothing ? nothing : Int(max_tokens),
        temperature === nothing ? nothing : Float64(temperature),
        top_p === nothing ? nothing : Float64(top_p),
        seed === nothing ? nothing : Int(seed),
        collect(String, stop)
    )
end
