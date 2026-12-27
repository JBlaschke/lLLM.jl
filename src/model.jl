# Model, load_model, forward!.
# The contract is docs/architecture.md, section 13.

export LayerWeights, Model, load_model, forward!

"The weights of one decoder layer; matrices are `(in, out)`, as stored."
struct LayerWeights{M, V}
    attn_norm::V
    q::M
    k::M
    v::M
    o::M
    q_norm::V
    k_norm::V
    mlp_norm::V
    gate::M
    up::M
    down::M
end

"""
    Model

A decoder: configuration, weights and rotary table. `head` is the same
array as `embed` when the embeddings are tied.
"""
struct Model{M, V}
    config::ModelConfig
    embed::M
    layers::Vector{LayerWeights{M, V}}
    final_norm::V
    head::M
    rope::RopeTable
end

"""
    KVCache(model; capacity = 4096)

An empty cache for `model`, with room for `capacity` positions (at most
`model.config.max_positions`): `Float32` arrays on the device of the
model's weights, also when the weights are 16-bit.
"""
function KVCache(model::Model{M}; capacity::Integer = 4096) where {M}
    cfg = model.config
    cap = min(capacity, cfg.max_positions)
    fresh() = _cache_array(
        model.embed, cfg.head_dim, cfg.num_kv_heads, cap
    )
    return KVCache(
        [fresh() for _ in 1:cfg.num_layers],
        [fresh() for _ in 1:cfg.num_layers],
        0,
        cfg.max_positions
    )
end

# An uninitialised Float32 array of the kind of `A`; the Metal extension
# adds a method for its arrays.
_cache_array(A::AbstractArray, dims...) = similar(A, Float32, dims...)

function _weight(w, name, dims...)
    if length(dims) == 2
        q = _qtensors(w, name, dims)
        q === nothing || return dequantize(QuantizedMatrix(q))
    end
    haskey(w, name) || throw(FormatError("tensor $name is missing"))
    x = tensor(w, name, Float32)
    size(x) == dims || throw(FormatError(
        "tensor $name has size $(size(x)), expected $dims"
    ))
    return x
end

"""
    load_model(dir; device = :cpu) -> Model

Load a model from a directory (or a name `model_dir` finds). On `:cpu`
the weights are `Float32` arrays, a `Model{Matrix{Float32},
Vector{Float32}}`; `:metal` puts them on the GPU and needs Metal.jl to
be loaded (`using Metal`). Tied embeddings are not read twice:
`head === embed`.
"""
function load_model(dir::AbstractString; device::Symbol = :cpu)
    if !isdir(dir)
        found = model_dir(dir)
        found === nothing && throw(ArgumentError("no model $dir"))
        dir = found
    end
    return _load_model(Val(device), dir)
end

# An extension adds the method for its device.
function _load_model(::Val{D}, dir) where {D}
    D == :metal && throw(ArgumentError(
        "device :metal needs Metal.jl: run `using Metal` first"
    ))
    throw(ArgumentError("unknown device :$D; use :cpu or :metal"))
end

function _load_model(::Val{:cpu}, dir)
    cfg = load_config(dir)
    cfg.family == :qwen3 || throw(ArgumentError("unsupported family"))
    cfg.head_dim % 2 == 0 || throw(ArgumentError("head_dim must be even"))
    cfg.num_heads % cfg.num_kv_heads == 0 || throw(ArgumentError(
        "num_heads must be a multiple of num_kv_heads"
    ))
    w = open_weights(dir)

    H  = cfg.hidden_size
    hd = cfg.head_dim
    nq = cfg.num_heads * hd
    nk = cfg.num_kv_heads * hd
    F  = cfg.intermediate_size
    V  = cfg.vocab_size

    layers = map(0:cfg.num_layers - 1) do i
        p = "model.layers.$i."
        LayerWeights(
            _weight(w, p * "input_layernorm.weight", H),
            _weight(w, p * "self_attn.q_proj.weight", H, nq),
            _weight(w, p * "self_attn.k_proj.weight", H, nk),
            _weight(w, p * "self_attn.v_proj.weight", H, nk),
            _weight(w, p * "self_attn.o_proj.weight", nq, H),
            _weight(w, p * "self_attn.q_norm.weight", hd),
            _weight(w, p * "self_attn.k_norm.weight", hd),
            _weight(w, p * "post_attention_layernorm.weight", H),
            _weight(w, p * "mlp.gate_proj.weight", H, F),
            _weight(w, p * "mlp.up_proj.weight", H, F),
            _weight(w, p * "mlp.down_proj.weight", F, H)
        )
    end
    embed = _weight(w, "model.embed_tokens.weight", H, V)
    head  = cfg.tie_embeddings ? embed : _weight(w, "lm_head.weight", H, V)
    return Model(
        cfg,
        embed,
        layers,
        _weight(w, "model.norm.weight", H),
        head,
        rope_table(hd, cfg.rope_theta, cfg.max_positions)
    )
end

"""
    forward!(model, cache, tokens; all_logits = false, trace = nothing)

Run the 0-based `tokens` at the positions after those in `cache`, append
their keys and values to it, and return the logits of the last position
`(vocab,)`, or of all positions `(vocab, T)`. `trace(name, x)` is called
with the hidden states after the embedding (`"embed"`) and after each
layer (`"layers.<i>"`, `i` from 0).
"""
function forward!(
            model::Model, cache::KVCache, tokens::AbstractVector{<:Integer};
            all_logits = false, trace = nothing
        )
    cfg = model.config
    hd  = cfg.head_dim
    eps = cfg.rms_norm_eps
    T   = length(tokens)
    p0  = length(cache)
    n   = p0 + T
    T > 0 || throw(ArgumentError("no tokens"))
    all(t -> 0 <= t < cfg.vocab_size, tokens) || throw(ArgumentError(
        "token id outside 0:$(cfg.vocab_size - 1)"
    ))
    reserve!(cache, n)

    # Arrays that the pass is done with are given back through `_free!`:
    # on the GPU the collector would keep them until Metal.jl forces a
    # collection. A caller of `trace` may keep what it is given, so
    # nothing it has seen is freed.
    keep = trace !== nothing
    x = embed(model.embed, tokens)
    trace === nothing || trace("embed", x)
    for (i, L) in enumerate(model.layers)
        a  = rmsnorm(x, L.attn_norm, eps)
        qp = linear(L.q, a)
        kp = linear(L.k, a)
        vp = linear(L.v, a)
        _free!(a)
        q0 = reshape(qp, hd, :, T)
        k0 = reshape(kp, hd, :, T)
        v  = reshape(vp, hd, :, T)
        q  = rmsnorm(q0, L.q_norm, eps)
        k  = rmsnorm(k0, L.k_norm, eps)
        _free!(q0, qp, k0, kp)
        rope!(q, model.rope, p0)
        rope!(k, model.rope, p0)
        _store!(cache.k[i], k, p0)
        _store!(cache.v[i], v, p0)
        _free!(k, v, vp)
        att  = attention(q, cache.k[i], cache.v[i], n)
        _free!(q)
        flat = reshape(att, :, T)
        o    = linear(L.o, flat)
        _free!(flat, att)
        y = _add(x, o)
        keep || _free!(x)
        _free!(o)
        m  = rmsnorm(y, L.mlp_norm, eps)
        g  = linear(L.gate, m)
        u  = linear(L.up, m)
        _free!(m)
        s  = swiglu(g, u)
        _free!(g, u)
        d  = linear(L.down, s)
        _free!(s)
        x = _add(y, d)
        _free!(y, d)
        trace === nothing || trace("layers.$(i - 1)", x)
    end
    cache.len = n

    last = all_logits ? x : x[:, T]
    h    = rmsnorm(last, model.final_norm, eps)
    keep || _free!(x)
    last === x || _free!(last)
    logits = linear(model.head, h)
    _free!(h)
    return logits
end
