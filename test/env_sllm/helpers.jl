# Shared by test/test_sllm_*.jl: stand-in models for the `local` backend of
# sLLM, and small helpers. Included into the module of each test file.
#
# `Scripted` says the tokens of `turn!(model, text)` one by one; `Folded` is
# the tiny random Qwen3 with token ids folded into its vocabulary, so that
# real logits (and a real KV cache) take part. Both work with the tiny
# tokenizer of the fixtures and the end token <|im_end|>.

using Random
using Sockets

const S   = sLLM
const Ext = Base.get_extension(lLLM, :lLLMsLLMExt)
Ext === nothing && error("lLLMsLLMExt is not loaded: `using sLLM, lLLM`")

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
    m.hook === nothing || m.hook(m.step)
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
end

function Folded(m)
    c      = m.config
    fields = [f => getfield(c, f) for f in fieldnames(ModelConfig)]
    config = ModelConfig(; fields..., eos_token_ids = Int32[IM_END])
    return Folded(m, config)
end

lLLM.KVCache(m::Folded; capacity = 4096) = KVCache(m.inner; capacity)

function lLLM.forward!(m::Folded, cache, tokens; kwargs...)
    folded = Int32[mod(t, 256) for t in tokens]
    return forward!(m.inner, cache, folded; kwargs...)
end

# A loader for `LocalBackend` that serves `models` (name => model), with the
# tiny tokenizer, and records what it was asked to load.
function stand_ins(models::Pair...)
    table = Dict{String,Any}(models)
    loads = Tuple{String,Symbol}[]
    function loader(native, device)
        push!(loads, (native, device))
        haskey(table, native) || throw(S.SLLMError(
            :not_found, "model `$native` is not there"
        ))
        return (table[native], tok)
    end
    return loader, loads
end

function local_backend(models::Pair...; kwargs...)
    loader, loads = stand_ins(models...)
    return Ext.LocalBackend(; loader, kwargs...), loads
end

spec(model = "scripted"; kwargs...) = S.SessionSpec(; model, kwargs...)
words(text) = S.ContentPart[S.TextPart(text)]

drain(ch) = collect(S.StreamEvent, ch)

# Send `text`, read the stream to its end, and return the events.
function ask!(s, text; options = S.TurnOptions())
    return drain(S.send!(s, words(text); options))
end

of_type(events, T) = [e for e in events if e isa T]
text_of(events) = join(e.text for e in of_type(events, S.TextDelta))
reasoning_of(events) = join(e.text for e in of_type(events, S.ReasoningDelta))
final_of(events) = events[end]

# What the context of a session holds, as text.
held(s) = decode(tok, s.ctx.tokens; skip_special = false)

function call_text(name, args::AbstractString)
    return "<tool_call>\n{\"name\": \"$name\", \"arguments\": $args}\n</tool_call>"
end
