export ParseEvent, TextEvent, ReasoningEvent, ToolCallEvent
export StreamParser, feed!, finish!

"""
Something the model said: [`TextEvent`](@ref), [`ReasoningEvent`](@ref) or
[`ToolCallEvent`](@ref).
"""
abstract type ParseEvent end

"Text for the user. Consecutive text events may be merged."
struct TextEvent <: ParseEvent
    text::String
end

"Text between `<think>` and `</think>`."
struct ReasoningEvent <: ParseEvent
    text::String
end

"A complete tool call."
struct ToolCallEvent <: ParseEvent
    call::ToolCall
end

"""
    StreamParser(family; reasoning = false)

Incremental parser of what a model generates. `feed!` takes pieces of
text and returns the events that became certain; `finish!` ends the
stream. With `reasoning = true` the stream starts inside a thinking
block (for a prompt that ends with `<think>\\n`). See
`docs/architecture.md`, section 10, for the rules.
"""
mutable struct StreamParser
    family::Symbol
    mode::Symbol            # :text, :think or :tool
    buf::String             # text not yet decided
    skip::Bool              # dropping the newlines at the start of a segment
    pend::Bool              # text mode: one trailing "\n" held back
    nl::Bool                # tool mode: the "\n" dropped before the tag
    npend::Int              # think mode: trailing "\n"s held back
    events::Vector{ParseEvent}
    finished::Bool
end

function StreamParser(family::Symbol; reasoning::Bool = false)
    family === :qwen3 || throw(ArgumentError(
        "no stream parser for model family :$family (supported: :qwen3)"
    ))
    return StreamParser(
        family, reasoning ? :think : :text, "", true, false, false, 0,
        ParseEvent[], false
    )
end

const _QWEN3_TEXT_TAGS  = ("<think>", "<tool_call>", "</think>")
const _QWEN3_THINK_TAGS = ("</think>",)
const _QWEN3_TOOL_TAGS  = ("</tool_call>",)

"""
    feed!(p::StreamParser, text) -> Vector{ParseEvent}

Add generated text; return the events that are now certain.
"""
function feed!(p::StreamParser, text::AbstractString)
    p.finished && throw(ArgumentError("feed! after finish!"))
    p.buf *= text
    _step!(p, false)
    return _take!(p)
end

"""
    finish!(p::StreamParser) -> Vector{ParseEvent}

End of the stream: return what was held back. A second call returns
nothing.
"""
function finish!(p::StreamParser)
    if !p.finished
        _step!(p, true)
        p.finished = true
    end
    return _take!(p)
end

function _take!(p::StreamParser)
    events   = p.events
    p.events = ParseEvent[]
    return events
end

function _push_text!(p::StreamParser, s::AbstractString)
    isempty(s) && return
    ev = p.events
    if !isempty(ev) && ev[end] isa TextEvent
        ev[end] = TextEvent(ev[end].text * s)
    else
        push!(ev, TextEvent(String(s)))
    end
end

function _push_reasoning!(p::StreamParser, s::AbstractString)
    isempty(s) && return
    ev = p.events
    if !isempty(ev) && ev[end] isa ReasoningEvent
        ev[end] = ReasoningEvent(ev[end].text * s)
    else
        push!(ev, ReasoningEvent(String(s)))
    end
end

# Text of the answer: leading newlines of a segment dropped, and the last
# newline held back, because a tool call after it would not make it text.
function _text!(p::StreamParser, s::AbstractString)
    isempty(s) && return
    if p.skip
        s = lstrip(==('\n'), s)
        isempty(s) && return
        p.skip = false
    end
    if p.pend
        s = "\n" * s
    end
    p.pend = endswith(s, "\n")
    p.pend && (s = chop(s))
    _push_text!(p, s)
end

function _flush_pend!(p::StreamParser)
    p.pend && _push_text!(p, "\n")
    p.pend = false
end

# Reasoning: newlines next to the tags dropped, as strip('\n') does.
function _reason!(p::StreamParser, s::AbstractString)
    isempty(s) && return
    if p.skip
        s = lstrip(==('\n'), s)
        isempty(s) && return
        p.skip = false
    end
    s = "\n"^p.npend * s
    t = rstrip(==('\n'), s)
    p.npend = ncodeunits(s) - ncodeunits(t)
    _push_reasoning!(p, t)
end

# Bytes a to b of s as a String; the cuts are always at ASCII tags.
_bytes(s::String, a, b = ncodeunits(s)) = String(codeunits(s)[a:b])

# Longest suffix of `buf` that is a proper prefix of one of `tags`.
function _holdback(buf::String, tags)
    n    = ncodeunits(buf)
    best = 0
    for tag in tags
        for k in min(length(tag) - 1, n):-1:(best + 1)
            if codeunits(buf)[n - k + 1:n] == codeunits(tag)[1:k]
                best = k
                break
            end
        end
    end
    return best
end

function _find_tag(buf::String, tags)
    best = nothing
    for tag in tags
        r = findfirst(tag, buf)
        r === nothing && continue
        if best === nothing || first(r) < first(best[1])
            best = (r, tag)
        end
    end
    return best
end

function _step!(p::StreamParser, final::Bool)
    while true
        buf = p.buf
        if p.mode === :text
            found = _find_tag(buf, _QWEN3_TEXT_TAGS)
            if found !== nothing
                r, tag = found
                _text!(p, _bytes(buf, 1, first(r) - 1))
                p.buf = _bytes(buf, last(r) + 1)
                if tag == "<think>"
                    _flush_pend!(p)
                    p.mode  = :think
                    p.skip  = true
                    p.npend = 0
                elseif tag == "<tool_call>"
                    p.nl   = p.pend
                    p.pend = false
                    p.mode = :tool
                else
                    _text!(p, tag)
                end
            else
                hold = final ? 0 : _holdback(buf, _QWEN3_TEXT_TAGS)
                cut  = ncodeunits(buf) - hold
                _text!(p, _bytes(buf, 1, cut))
                p.buf = _bytes(buf, cut + 1)
                final && _flush_pend!(p)
                return
            end
        elseif p.mode === :think
            found = _find_tag(buf, _QWEN3_THINK_TAGS)
            if found !== nothing
                r, _ = found
                _reason!(p, _bytes(buf, 1, first(r) - 1))
                p.buf   = _bytes(buf, last(r) + 1)
                p.mode  = :text
                p.skip  = true
                p.pend  = false
                p.npend = 0
            else
                hold = final ? 0 : _holdback(buf, _QWEN3_THINK_TAGS)
                cut  = ncodeunits(buf) - hold
                _reason!(p, _bytes(buf, 1, cut))
                p.buf = _bytes(buf, cut + 1)
                final && (p.npend = 0)
                return
            end
        else
            found = _find_tag(buf, _QWEN3_TOOL_TAGS)
            if found !== nothing
                r, _ = found
                body  = _bytes(buf, 1, first(r) - 1)
                p.buf = _bytes(buf, last(r) + 1)
                _finish_call!(p, body, true)
            elseif final
                p.buf = ""
                _finish_call!(p, buf, false)
                return
            else
                return
            end
        end
    end
end

function _finish_call!(p::StreamParser, body::String, closed::Bool)
    call = _parse_call(body)
    if call === nothing
        _push_text!(p, p.nl ? "\n" : "")
        _push_text!(p, "<tool_call>" * body)
        closed && _push_text!(p, "</tool_call>")
        p.skip = false
    else
        push!(p.events, ToolCallEvent(call))
        p.skip = true
    end
    p.pend = false
    p.nl   = false
    p.mode = :text
end

# {"name": str, "arguments": object}, or nothing. The arguments are the
# exact text the model wrote; only if that cannot be found robustly are
# they written again in Python's json.dumps format.
function _parse_call(body::AbstractString)
    b = String(strip(body))
    v = try
        JSON.parse(b)
    catch
        return nothing
    end
    v isa AbstractDict || return nothing
    name = get(v, "name", nothing)
    args = get(v, "arguments", nothing)
    name isa AbstractString || return nothing
    args isa AbstractDict   || return nothing
    text = try
        _arguments_span(b)
    catch
        nothing
    end
    text === nothing && (text = _py_json(args))
    return ToolCall("", String(name), text)
end

# The text of the value of the last top-level "arguments" key of a JSON
# object that is already known to be valid.
function _arguments_span(b::String)
    s = codeunits(b)
    n = length(s)
    function ws(i)
        while i <= n && s[i] in (0x20, 0x09, 0x0a, 0x0d)
            i += 1
        end
        return i
    end
    function skip_string(i)
        i += 1
        while s[i] != UInt8('"')
            i += s[i] == UInt8('\\') ? 2 : 1
        end
        return i + 1
    end
    function skip_value(i)
        c = s[i]
        if c == UInt8('"')
            return skip_string(i)
        elseif c == UInt8('{') || c == UInt8('[')
            depth = 0
            while true
                c = s[i]
                if c == UInt8('"')
                    i = skip_string(i)
                    continue
                elseif c == UInt8('{') || c == UInt8('[')
                    depth += 1
                elseif c == UInt8('}') || c == UInt8(']')
                    depth -= 1
                end
                i += 1
                depth == 0 && return i
            end
        else
            while i <= n && !(s[i] in (
                        UInt8(','), UInt8('}'), UInt8(']'),
                        0x20, 0x09, 0x0a, 0x0d
                    ))
                i += 1
            end
            return i
        end
    end
    i = ws(1)
    s[i] == UInt8('{') || return nothing
    i = ws(i + 1)
    found = nothing
    while s[i] != UInt8('}')
        j   = skip_string(i)
        key = JSON.parse(String(s[i:j - 1]))
        i   = ws(j)
        s[i] == UInt8(':') || return nothing
        i = ws(i + 1)
        j = skip_value(i)
        key == "arguments" && (found = (i, j - 1))
        i = ws(j)
        s[i] == UInt8(',') && (i = ws(i + 1))
    end
    found === nothing && return nothing
    return String(s[found[1]:found[2]])
end
