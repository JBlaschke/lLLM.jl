# Shared by test/test_serve*.jl: stand-in models for `lLLM.serve`, and a
# client that talks to it over in-process pipes. Included into the module of
# each test file.
#
# `Scripted` says the tokens of `turn!(model, text)` one by one; `Folded` is
# the tiny random Qwen3 with token ids folded into its vocabulary, so that
# real logits (and a real KV cache) take part. `Hooked` wraps a model and
# calls `hook(cached, new)` at the start of every forward pass, so that a
# test can hold a generation. All work with the tiny tokenizer of the
# fixtures and the end token <|im_end|>.

import JSON

const tok    = load_tokenizer(joinpath(FIXTURES, "tiny-tokenizer"))
const tiny   = load_model(joinpath(FIXTURES, "tiny-qwen3"))
const IM_END = Int32(1002)

# `hook(step)` runs at the start of every forward! of a turn (step counts
# from 1); `first` records (positions already cached, tokens run) of the
# first call of each turn, which is the prefill.
mutable struct Scripted
    config::ModelConfig
    script::Vector{Int32}
    step::Int
    hook::Any
    first::Vector{Tuple{Int,Int}}
end

function Scripted(; max_positions = 4096, eos = [IM_END])
    config = ModelConfig(
        vocab_size = vocab_size(tok), hidden_size = 1, intermediate_size = 1,
        num_layers = 1, num_heads = 1, max_positions = max_positions,
        eos_token_ids = Int32.(eos)
    )
    return Scripted(config, Int32[IM_END], 0, nothing, Tuple{Int,Int}[])
end

function turn!(m::Scripted, text::AbstractString; eos::Bool = true)
    m.script = vcat(encode(tok, text), eos ? [IM_END] : Int32[])
    m.step   = 0
    return m
end

function lLLM.KVCache(m::Scripted; capacity = 4096)
    cap = min(capacity, m.config.max_positions)
    return KVCache(
        [zeros(Float32, 1, 1, cap)], [zeros(Float32, 1, 1, cap)],
        0, m.config.max_positions
    )
end

function lLLM.forward!(m::Scripted, cache, tokens; kwargs...)
    m.step += 1
    m.step == 1 && push!(m.first, (length(cache), length(tokens)))
    m.hook === nothing || Base.invokelatest(m.hook, m.step)
    n = length(cache) + length(tokens)
    reserve!(cache, n)
    cache.len = n
    next   = m.script[min(m.step, length(m.script))]
    logits = zeros(Float32, m.config.vocab_size)
    logits[next + 1] = 100
    return logits
end

struct Folded{M}
    inner::M
    config::ModelConfig
    hook::Base.RefValue{Any}
end

function Folded(m)
    c      = m.config
    fields = [f => getfield(c, f) for f in fieldnames(ModelConfig)]
    config = ModelConfig(; fields..., eos_token_ids = Int32[IM_END])
    return Folded(m, config, Ref{Any}(nothing))
end

lLLM.KVCache(m::Folded; capacity = 4096) = KVCache(m.inner; capacity)

function lLLM.forward!(m::Folded, cache, tokens; kwargs...)
    m.hook[] === nothing || Base.invokelatest(
        m.hook[], length(cache), length(tokens)
    )
    folded = Int32[mod(t, 256) for t in tokens]
    return forward!(m.inner, cache, folded; kwargs...)
end

# A loader for `serve` that serves `models` (name => model) with the tiny
# tokenizer and records what it was asked to load. A name that is not in the
# table is not in the cache.
function stand_ins(models::Pair...)
    table = Dict{String,Any}(models)
    loads = Tuple{String,Symbol}[]
    function loader(native, device)
        push!(loads, (native, device))
        haskey(table, native) || return nothing
        return (table[native], tok)
    end
    return loader, loads
end

# A cache directory with two models that `list_models` finds: one with a
# readable configuration and one without.
function fake_cache(dir)
    for (name, config) in (
                "org--tiny" => read(joinpath(FIXTURES, "tiny-qwen3", "config.json"), String),
                "org--broken" => """{"model_type": "qwen3"}""",
            )
        snap = joinpath(dir, "models--$name", "snapshots", "abc")
        mkpath(snap)
        write(joinpath(snap, "config.json"), config)
        write(joinpath(snap, "tokenizer.json"), "{}")
        write_safetensors(
            joinpath(snap, "model.safetensors"), ["a" => Float32[1, 2]]
        )
        mkpath(joinpath(dir, "models--$name", "refs"))
        write(joinpath(dir, "models--$name", "refs", "main"), "abc")
    end
    return dir
end

#______________________________________________________________________________
# A client
#

mutable struct Client
    input::IO                       # the client writes requests here
    output::IO                      # and reads the answers here
    server::Task
    lines::Vector{Any}          # every line the server wrote, parsed
    raw::Vector{String}
    bad::Vector{String}         # lines that are not one JSON object
    reader::Task
end

# Starts `serve` on pipes with a stand-in loader for `models`.
function start(models::Pair...; kwargs...)
    loader, loads = stand_ins(models...)
    return start_with(; loader, kwargs...), loads
end

function pipe()
    p = Base.Pipe()
    Base.link_pipe!(p; reader_supports_async = true, writer_supports_async = true)
    return p
end

function start_with(; kwargs...)
    requests = pipe()
    answers  = pipe()
    input    = requests.in
    output   = answers.out
    server = @async try
        serve(requests.out, answers.in; kwargs...)
    finally
        close(answers.in)
    end
    return attach(input, output, server)
end

# A client for a server that is running behind `input` and `output`;
# `server` is a task that ends when it does.
function attach(input::IO, output::IO, server::Task)
    lines = Any[]
    raw   = String[]
    bad   = String[]
    reader = @async for line in eachline(output)
        push!(raw, line)
        value = try
            JSON.parse(line)
        catch
            nothing
        end
        if value isa AbstractDict
            push!(lines, value)
        else
            push!(bad, line)
        end
    end
    return Client(input, output, server, lines, raw, bad, reader)
end

function send(c::Client, obj)
    write(c.input, JSON.json(obj) * "\n")
    return nothing
end

send_raw(c::Client, text) = write(c.input, text)

# The first line, after the ones before `from`, for which `f` holds.
function wait_line(f, c::Client; timeout = 30.0, from = 1)
    t0 = time()
    while time() - t0 < timeout
        i = findnext(f, c.lines, from)
        i === nothing || return c.lines[i]
        sleep(0.002)
    end
    error("timeout waiting for a line; so far: $(c.raw)")
end

const TERMINAL = ("result", "end", "error")

mine(c::Client, id) = [l for l in c.lines if isequal(get(l, "id", missing), id)]

# Waits for the terminal line of request `id`; returns its lines.
function lines_of(c::Client, id; timeout = 30.0)
    wait_line(c; timeout) do l
        isequal(get(l, "id", missing), id) && l["event"] in TERMINAL
    end
    return mine(c, id)
end

# One request, to its terminal line.
function ask(c::Client, obj; timeout = 30.0)
    send(c, obj)
    return lines_of(c, obj["id"]; timeout)
end

function close_and_wait(c::Client; timeout = 30.0)
    close(c.input)
    status = timedwait(() -> istaskdone(c.server), timeout)
    status == :ok || error("serve did not end after the input")
    wait(c.server)
    wait(c.reader)
    return nothing
end

function generate_request(id, messages; kwargs...)
    o = Dict{String,Any}(
        "id" => id, "op" => "generate", "model" => "scripted",
        "messages" => messages
    )
    for (k, v) in kwargs
        o[String(k)] = v
    end
    return o
end

user(text) = Dict{String,Any}("role" => "user", "content" => text)
system(text) = Dict{String,Any}("role" => "system", "content" => text)

terminal(lines) = lines[end]
kind(lines, event) = [l for l in lines if l["event"] == event]
joined(lines, event) = join(l["text"] for l in kind(lines, event))

function call_text(name, args::AbstractString)
    return "<tool_call>\n{\"name\": \"$name\", \"arguments\": $args}\n</tool_call>"
end

# A gate: `hold!(model)` makes the forward pass of step `at` wait; the
# channel `reached` tells that it did, `go` lets it on.
function hold!(model::Scripted; at = 1)
    reached = Channel{Bool}(10)
    go      = Channel{Bool}(10)
    model.hook = step -> begin
        if step == at
            put!(reached, true)
            take!(go)
        end
    end
    return reached, go
end
