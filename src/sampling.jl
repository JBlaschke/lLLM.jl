# choosing the next token from logits.
# The contract is docs/architecture.md, section 4.

export SamplingParams, sample

"""
    SamplingParams(; temperature = 0.0, top_k = 0, top_p = 1.0, min_p = 0.0)

How `sample` chooses a token. Temperature 0 means greedy; `top_k` 0,
`top_p` 1 and `min_p` 0 mean the filter is off.
"""
Base.@kwdef struct SamplingParams
    temperature::Float64 = 0.0
    top_k::Int           = 0
    top_p::Float64       = 1.0
    min_p::Float64       = 0.0
end

# Logits of the allowed tokens, -Inf elsewhere.
function _masked_logits(logits, allowed, scale)
    n = length(logits)
    w = fill(-Inf, n)
    if allowed === nothing
        for i in 1:n
            w[i] = logits[i] * scale
        end
    elseif allowed isa AbstractVector{Bool}
        length(allowed) == n || throw(ArgumentError(
            "allowed has length $(length(allowed)), the vocabulary $n"
        ))
        for i in 1:n
            allowed[i] && (w[i] = logits[i] * scale)
        end
    else
        for id in allowed
            0 <= id < n || throw(ArgumentError(
                "allowed token id $id outside 0:$(n - 1)"
            ))
            w[id + 1] = logits[id + 1] * scale
        end
    end
    return w
end

function _greedy(logits, allowed)
    best  = 0
    bestv = -Inf
    n     = length(logits)
    mask  = allowed isa AbstractVector{Bool} ? allowed : nothing
    if allowed !== nothing && mask === nothing
        mask = falses(n)
        for id in allowed
            0 <= id < n || throw(ArgumentError(
                "allowed token id $id outside 0:$(n - 1)"
            ))
            mask[id + 1] = true
        end
    end
    mask === nothing || length(mask) == n || throw(ArgumentError(
        "allowed has length $(length(mask)), the vocabulary $n"
    ))
    for i in 1:n
        (mask === nothing || mask[i]) || continue
        v = logits[i]
        if best == 0 || v > bestv
            best  = i
            bestv = v
        end
    end
    best == 0 && throw(ArgumentError("sample: no token is allowed"))
    return Int32(best - 1)
end

"""
    sample(logits, params, rng; allowed = nothing) -> Int32

Choose a token (a 0-based id) from `logits`. Greedy for temperature 0
(ties go to the lowest id). Otherwise, in this order: divide by the
temperature, keep the `top_k` largest (ties with the smallest of them
are kept, as in `transformers`), keep the smallest set of most probable
tokens whose probability sums to `top_p`, drop tokens below `min_p`
times the largest probability, and draw from the rest. `allowed` is a
collection of 0-based ids or a `BitVector` over the vocabulary; other
tokens are excluded first.
"""
function sample(
            logits::AbstractVector{<:Real}, params::SamplingParams, rng;
            allowed = nothing
        )
    params.temperature >= 0 ||
        throw(ArgumentError("temperature must not be negative"))
    params.top_k >= 0 ||
        throw(ArgumentError("top_k must not be negative"))
    0 < params.top_p <= 1 ||
        throw(ArgumentError("top_p must be in (0, 1]"))
    0 <= params.min_p <= 1 ||
        throw(ArgumentError("min_p must be in [0, 1]"))
    isempty(logits) && throw(ArgumentError("sample: no logits"))
    params.temperature == 0 && return _greedy(logits, allowed)

    w     = _masked_logits(logits, allowed, 1 / params.temperature)
    alive = count(isfinite, w)
    alive == 0 && throw(ArgumentError("sample: no token is allowed"))

    if 0 < params.top_k < alive
        threshold = partialsort(w, params.top_k; rev = true)
        for i in eachindex(w)
            w[i] < threshold && (w[i] = -Inf)
        end
    end

    candidates = findall(isfinite, w)
    top        = maximum(w[i] for i in candidates)
    p          = [exp(w[i] - top) for i in candidates]
    p        ./= sum(p)

    if params.top_p < 1
        order = sortperm(p; rev = true, alg = MergeSort)
        total = 0.0
        stop  = length(order)
        for (rank, j) in enumerate(order)
            total += p[j]
            # the tolerance keeps a sum that is top_p in exact arithmetic
            if total >= params.top_p * (1 - 1e-12)
                stop = rank
                break
            end
        end
        for rank in stop + 1:length(order)
            p[order[rank]] = 0.0
        end
    end

    if params.min_p > 0
        limit = params.min_p * maximum(p)
        for j in eachindex(p)
            p[j] < limit && (p[j] = 0.0)
        end
    end

    r      = rand(rng) * sum(p)
    cum    = 0.0
    chosen = 0
    for j in eachindex(p)
        p[j] > 0 || continue
        chosen  = j
        cum    += p[j]
        r < cum && break
    end
    return Int32(candidates[chosen] - 1)
end
