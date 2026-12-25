export render_prompt

"""
    render_prompt(family, messages, tools = Tool[];
        add_generation_prompt = true, thinking = true) -> String

The prompt text of a conversation, as the chat template of the model
family writes it (byte for byte). For `:qwen3`, `thinking = false` is
`enable_thinking = false`. An unknown family raises `ArgumentError`.
"""
function render_prompt(
            family::Symbol, messages, tools = Tool[];
            add_generation_prompt = true, thinking = true
        )
    return _render_prompt(
        Val(family), collect(ChatMessage, messages), collect(Tool, tools),
        add_generation_prompt, thinking
    )
end

function _render_prompt(::Val{F}, messages, tools, gen, thinking) where F
    throw(ArgumentError(
        "no chat template for model family :$F (supported: :qwen3)"
    ))
end

# JSON as Python's json.dumps(x, ensure_ascii = False) writes it.

function _py_json(x)
    io = IOBuffer()
    _py_json(io, x)
    return String(take!(io))
end

_py_json(io::IO, ::Nothing) = print(io, "null")
_py_json(io::IO, x::Missing) = print(io, "null")
_py_json(io::IO, x::Bool) = print(io, x ? "true" : "false")
_py_json(io::IO, x::Integer) = print(io, x)
_py_json(io::IO, x::Symbol) = _py_json(io, String(x))
_py_json(io::IO, x::AbstractFloat) = print(io, _py_float(x))

function _py_json(io::IO, s::AbstractString)
    print(io, '"')
    for c in s
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif c == '\b'
            print(io, "\\b")
        elseif c == '\f'
            print(io, "\\f")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c), base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
end

function _py_json(io::IO, v::Union{AbstractVector, Tuple})
    print(io, '[')
    first = true
    for x in v
        first || print(io, ", ")
        first = false
        _py_json(io, x)
    end
    print(io, ']')
end

function _py_json(io::IO, d::Union{AbstractDict, NamedTuple})
    print(io, '{')
    first = true
    for (k, x) in pairs(d)
        first || print(io, ", ")
        first = false
        _py_json(io, string(k))
        print(io, ": ")
        _py_json(io, x)
    end
    print(io, '}')
end

# Python's repr of a float: shortest digits that round-trip, positional
# notation for decimal exponents -4 to 15, otherwise d[.ddd]e+XX.
function _py_float(x::AbstractFloat)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Infinity" : "-Infinity"
    x = Float64(x)
    sign = (x < 0 || (x == 0 && signbit(x))) ? "-" : ""
    x = abs(x)
    x == 0 && return sign * "0.0"
    mant, _, ex = _partition(string(x), 'e')
    whole, _, frac = _partition(mant, '.')
    digits = whole * frac
    e10    = (isempty(ex) ? 0 : parse(Int, ex)) + length(whole) - 1
    lead   = length(digits) - length(lstrip(==('0'), digits))
    digits = lstrip(==('0'), digits)
    e10   -= lead
    digits = rstrip(==('0'), digits)
    n = length(digits)
    if e10 < -4 || e10 >= 16
        m = n == 1 ? digits : digits[1:1] * "." * digits[2:end]
        es = string(abs(e10), pad = 2)
        return sign * m * "e" * (e10 < 0 ? "-" : "+") * es
    elseif e10 < 0
        return sign * "0." * "0"^(-e10 - 1) * digits
    elseif n <= e10 + 1
        return sign * digits * "0"^(e10 + 1 - n) * ".0"
    else
        return sign * digits[1:e10 + 1] * "." * digits[e10 + 2:end]
    end
end

function _partition(s::AbstractString, c::Char)
    i = findfirst(==(c), s)
    i === nothing && return (String(s), "", "")
    return (String(s[1:prevind(s, i)]), string(c), String(s[nextind(s, i):end]))
end

_py_lstrip_nl(s::AbstractString) = lstrip(==('\n'), s)
_py_rstrip_nl(s::AbstractString) = rstrip(==('\n'), s)
_py_strip_nl(s::AbstractString)  = strip(==('\n'), s)

function _tool_json(t::Tool)
    io = IOBuffer()
    print(io, "{\"type\": \"function\", \"function\": {\"name\": ")
    _py_json(io, t.name)
    print(io, ", \"description\": ")
    _py_json(io, t.description)
    print(io, ", \"parameters\": ")
    _py_json(io, t.parameters)
    print(io, "}}")
    return String(take!(io))
end

# Qwen3. Each branch of the Jinja template, in its order; the fixtures
# (test/fixtures/template_cases_qwen3.json) are the truth for whitespace.
function _render_prompt(::Val{:qwen3}, messages, tools, gen, thinking)
    io = IOBuffer()
    n  = length(messages)

    has_system = n > 0 && messages[1].role == :system
    if !isempty(tools)
        print(io, "<|im_start|>system\n")
        has_system && print(io, messages[1].content, "\n\n")
        print(
            io,
            "# Tools\n\nYou may call one or more functions to assist with ",
            "the user query.\n\nYou are provided with function signatures ",
            "within <tools></tools> XML tags:\n<tools>"
        )
        for t in tools
            print(io, "\n", _tool_json(t))
        end
        print(
            io,
            "\n</tools>\n\nFor each function call, return a json object ",
            "with function name and arguments within <tool_call>",
            "</tool_call> XML tags:\n<tool_call>\n{\"name\": ",
            "<function-name>, \"arguments\": <args-json-object>}\n",
            "</tool_call><|im_end|>\n"
        )
    elseif has_system
        print(io, "<|im_start|>system\n", messages[1].content, "<|im_end|>\n")
    end

    # the last user message that is not a wrapped tool response
    last_query = n
    for i in n:-1:1
        m = messages[i]
        if m.role == :user && !(
                    startswith(m.content, "<tool_response>")
                    && endswith(m.content, "</tool_response>")
                )
            last_query = i
            break
        end
    end

    for (i, m) in enumerate(messages)
        content = m.content
        role    = m.role
        if role == :user || (role == :system && i != 1)
            print(io, "<|im_start|>", role, "\n", content, "<|im_end|>\n")
        elseif role == :assistant
            reasoning = ""
            if !isempty(m.reasoning)
                reasoning = m.reasoning
            elseif occursin("</think>", content)
                parts     = split(content, "</think>")
                head      = _py_rstrip_nl(parts[1])
                reasoning = _py_lstrip_nl(last(split(head, "<think>")))
                content   = _py_lstrip_nl(last(parts))
            end
            print(io, "<|im_start|>assistant\n")
            if i > last_query && (i == n || !isempty(reasoning))
                print(
                    io, "<think>\n", _py_strip_nl(reasoning), "\n</think>\n\n",
                    _py_lstrip_nl(content)
                )
            else
                print(io, content)
            end
            for (j, tc) in enumerate(m.tool_calls)
                if (j == 1 && !isempty(content)) || j > 1
                    print(io, "\n")
                end
                print(io, "<tool_call>\n{\"name\": \"", tc.name)
                print(io, "\", \"arguments\": ", tc.arguments, "}\n</tool_call>")
            end
            print(io, "<|im_end|>\n")
        elseif role == :tool
            if i == 1 || messages[i - 1].role != :tool
                print(io, "<|im_start|>user")
            end
            print(io, "\n<tool_response>\n", content, "\n</tool_response>")
            if i == n || messages[i + 1].role != :tool
                print(io, "<|im_end|>\n")
            end
        end
    end

    if gen
        print(io, "<|im_start|>assistant\n")
        thinking || print(io, "<think>\n\n</think>\n\n")
    end
    return String(take!(io))
end
