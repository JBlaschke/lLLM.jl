# Context, prefill!, generate.
# The contract is docs/architecture.md, section 14.

export Context, GenerationResult, prefill!, generate

"""
    Context(model; capacity = 4096)

A model with its KV cache and the tokens the cache holds. `tokens` is
always exactly what the cache holds, also after an error or an interrupt.
Works with any model that supports `forward!`, `KVCache(model; capacity)`
and `model.config`.
"""
mutable struct Context{M}
    model::M
    cache::KVCache
    tokens::Vector{Int32}
end

function Context(model; capacity::Integer = 4096)
    return Context(model, KVCache(model; capacity), Int32[])
end

"""
    release!(ctx)

Give the memory of the context's cache back now (see `release!` of a
`KVCache`). The context must not be used again.
"""
function release!(ctx::Context)
    release!(ctx.cache)
    empty!(ctx.tokens)
    return nothing
end

# Logits on the CPU, for `sample`; the Metal extension adds a method that
# copies from the GPU and frees the array it is given.
_host(x) = x

function _common_prefix(a, b)
    n = min(length(a), length(b))
    i = 0
    while i < n && a[i + 1] == b[i + 1]
        i += 1
    end
    return i
end

"""
    prefill!(ctx, tokens; chunk = 512) -> logits

Make the context hold exactly `tokens` (0-based ids): keep the longest
common prefix with `ctx.tokens`, drop the rest of the cache, run the
remaining tokens in chunks of at most `chunk`, and return the logits of
the last position. If nothing would be left to run, the last token is run
again, because its logits are needed. Empty `tokens`, or more than the
model's `max_positions`, raise `ArgumentError` before anything changes.
"""
function prefill!(
            ctx::Context, tokens::AbstractVector{<:Integer};
            chunk::Integer = 512
        )
    tokens = collect(Int32, tokens)       # may be ctx.tokens itself
    n      = length(tokens)
    n > 0 || throw(ArgumentError("no tokens"))
    chunk >= 1 || throw(ArgumentError("chunk must be at least 1"))
    limit = ctx.cache.max_positions
    n <= limit || throw(ArgumentError(
        "$n tokens exceed the model's limit of $limit positions"
    ))
    keep = min(_common_prefix(tokens, ctx.tokens), n - 1)
    truncate!(ctx.cache, keep)
    resize!(ctx.tokens, keep)
    logits = nothing
    for first in keep + 1:chunk:n
        piece  = tokens[first:min(first + chunk - 1, n)]
        _free!(logits)
        logits = forward!(ctx.model, ctx.cache, piece)
        append!(ctx.tokens, piece)
    end
    return _host(logits)
end

"""
    GenerationResult

What `generate` returns. `tokens` are the generated tokens without the end
token, `text` is their text up to a stop string. `finish` is `:stop` (an
end token), `:length`, `:stop_sequence` or `:interrupted`.
`prompt_tokens` is the length of the prompt, `cached_tokens` how many of
them the context held already (the common prefix; one token of it is run
again when the context held the whole prompt).
"""
Base.@kwdef struct GenerationResult
    tokens::Vector{Int32}
    text::String
    finish::Symbol
    prompt_tokens::Int
    cached_tokens::Int
    prefill_seconds::Float64
    decode_seconds::Float64
end

# Delivers text to `on_text` and collects it, holding back the end of the
# text while it could still be the beginning of a stop string.
mutable struct _TextSink{F}
    stops::Vector{String}
    held::String
    text::IOBuffer
    on_text::F
end

function _emit!(s::_TextSink, bytes::AbstractVector{UInt8})
    isempty(bytes) && return
    piece = String(bytes)
    write(s.text, piece)
    s.on_text === nothing || s.on_text(piece)
    return
end

# Length in bytes of the longest suffix of `held` that is a proper prefix
# of a stop string.
function _stop_holdback(held::String, stops)
    h    = codeunits(held)
    n    = length(h)
    best = 0
    for stop in stops
        s = codeunits(stop)
        for k in min(n, length(s) - 1):-1:best + 1
            if view(h, n - k + 1:n) == view(s, 1:k)
                best = k
                break
            end
        end
    end
    return best
end

# Takes the next piece of text; true when a stop string is complete (then
# the text before it is delivered and the rest dropped). `final` releases
# what is held back.
function _accept!(s::_TextSink, piece::String; final::Bool = false)
    held  = s.held * piece
    bytes = codeunits(held)
    cut   = 0
    for stop in s.stops
        r = findfirst(stop, held)
        r === nothing && continue
        cut = cut == 0 ? first(r) : min(cut, first(r))
    end
    if cut > 0
        _emit!(s, view(bytes, 1:cut - 1))
        s.held = ""
        return true
    end
    keep = final ? 0 : _stop_holdback(held, s.stops)
    _emit!(s, view(bytes, 1:length(bytes) - keep))
    s.held = String(bytes[length(bytes) - keep + 1:end])
    return false
end

"""
    generate(ctx, tokenizer, prompt_tokens; max_tokens = 1024,
        sampling = SamplingParams(), rng = default_rng(), stop = String[],
        on_text = nothing, should_stop = nothing) -> GenerationResult

Prefill the context with `prompt_tokens`, then sample tokens until

- an end token of the model (`:stop`; it is not part of the result, but
  it is appended to the context when there is room, so that the next
  turn, whose prompt has `<|im_end|>` after the answer, reuses it),
- `max_tokens` tokens, or no room left in the context (`:length`),
- a stop string in the text (`:stop_sequence`; the text ends before it,
  and no part of it reaches `on_text`),
- `should_stop()` returning true, checked before each token
  (`:interrupted`).

Every generated token, also the last, is run through the model and
appended to the context, so that `result.tokens` is always inside
`ctx.tokens`. The text is the `Detokenizer`'s with `skip_special =
false`: `<think>`, `<tool_call>` and any other added token appear as
written, which is what `StreamParser` reads. `on_text(piece)` receives
complete UTF-8 text; the pieces joined are `result.text`.
"""
function generate(
            ctx::Context, tokenizer::Tokenizer,
            prompt_tokens::AbstractVector{<:Integer};
            max_tokens::Integer = 1024,
            sampling            = SamplingParams(),
            rng                 = Random.default_rng(),
            stop                = String[],
            on_text             = nothing,
            should_stop         = nothing,
            chunk::Integer      = 512
        )
    max_tokens >= 0 || throw(ArgumentError("max_tokens must not be negative"))
    stops = collect(String, stop isa AbstractString ? [stop] : stop)
    any(isempty, stops) && throw(ArgumentError("empty stop string"))

    cached = _common_prefix(prompt_tokens, ctx.tokens)
    t0     = time_ns()
    logits = prefill!(ctx, prompt_tokens; chunk)
    t1     = time_ns()

    eos       = ctx.model.config.eos_token_ids
    limit     = ctx.cache.max_positions
    detok     = Detokenizer(tokenizer)
    sink      = _TextSink(stops, "", IOBuffer(), on_text)
    generated = Int32[]
    finish    = :length
    while true
        if length(generated) >= max_tokens || length(ctx.tokens) >= limit
            break
        elseif should_stop !== nothing && should_stop()
            finish = :interrupted
            break
        end
        id = sample(logits, sampling, rng)
        if id in eos
            if length(ctx.tokens) < limit
                _free!(forward!(ctx.model, ctx.cache, Int32[id]))
                push!(ctx.tokens, id)
            end
            finish = :stop
            break
        end
        logits = _host(forward!(ctx.model, ctx.cache, Int32[id]))
        push!(ctx.tokens, id)
        push!(generated, id)
        if _accept!(sink, push!(detok, id))
            finish = :stop_sequence
            break
        end
    end
    if finish != :stop_sequence && _accept!(sink, flush!(detok); final = true)
        finish = :stop_sequence
    end
    t2 = time_ns()

    return GenerationResult(
        tokens          = generated,
        text            = String(take!(sink.text)),
        finish          = finish,
        prompt_tokens   = length(prompt_tokens),
        cached_tokens   = cached,
        prefill_seconds = (t1 - t0) / 1e9,
        decode_seconds  = (t2 - t1) / 1e9
    )
end
