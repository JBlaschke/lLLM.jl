# load_model(dir; device = :metal): the weights as 16-bit MtlArrays.
#
# A bfloat16 file is not copied: its mapped bytes become a Metal buffer
# (`unsafe_wrap`) and are viewed as `Core.BFloat16`. A Float16 file works the
# same way. A Float32 or Float64 file (the test models) is rounded to
# Float16. Norm weights are small and become Float32 arrays.

# The kernels read two weights as one 32-bit word, so a tensor that does
# not start at a multiple of 4 bytes cannot be used where it lies.
function _on_gpu(raw::Array)
    UInt(pointer(raw)) % 4 == 0 && return unsafe_wrap(MtlArray, raw)
    return MtlArray(raw)
end

function _matrix(w, name, dims...)
    q = lLLM._qtensors(w, name, dims)
    q === nothing || return _quantized(q)
    haskey(w, name) || throw(FormatError("tensor $name is missing"))
    info = w[name]
    Tuple(reverse(info.shape)) == dims || throw(FormatError(
        "tensor $name has size $(Tuple(reverse(info.shape))), " *
        "expected $dims"
    ))
    iseven(dims[1]) || throw(ArgumentError(
        "tensor $name has $(dims[1]) inputs; device :metal needs an " *
        "even number"
    ))
    if info.dtype == :BF16
        return reinterpret(BF16, _on_gpu(raw_tensor(w, name)))
    elseif info.dtype == :F16
        return _on_gpu(raw_tensor(w, name))
    end
    x = tensor(w, name, Float32)
    maximum(abs, x) <= floatmax(Float16) || throw(FormatError(
        "tensor $name does not fit in Float16"
    ))
    return MtlArray(Float16.(x))
end

function _vector(w, name, n)
    haskey(w, name) || throw(FormatError("tensor $name is missing"))
    x = tensor(w, name, Float32)
    size(x) == (n,) || throw(FormatError(
        "tensor $name has size $(size(x)), expected ($n,)"
    ))
    return MtlVector{Float32, Metal.PrivateStorage}(x)
end

function lLLM._load_model(::Val{:metal}, dir)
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
            _vector(w, p * "input_layernorm.weight", H),
            _matrix(w, p * "self_attn.q_proj.weight", H, nq),
            _matrix(w, p * "self_attn.k_proj.weight", H, nk),
            _matrix(w, p * "self_attn.v_proj.weight", H, nk),
            _matrix(w, p * "self_attn.o_proj.weight", nq, H),
            _vector(w, p * "self_attn.q_norm.weight", hd),
            _vector(w, p * "self_attn.k_norm.weight", hd),
            _vector(w, p * "post_attention_layernorm.weight", H),
            _matrix(w, p * "mlp.gate_proj.weight", H, F),
            _matrix(w, p * "mlp.up_proj.weight", H, F),
            _matrix(w, p * "mlp.down_proj.weight", F, H)
        )
    end
    embed = _matrix(w, "model.embed_tokens.weight", H, V)
    head  = cfg.tie_embeddings ? embed : _matrix(w, "lm_head.weight", H, V)
    table = rope_table(hd, cfg.rope_theta, cfg.max_positions)
    return Model(
        cfg,
        embed,
        layers,
        _vector(w, "model.norm.weight", H),
        head,
        RopeTable(
            MtlMatrix{Float32, Metal.PrivateStorage}(table.cos),
            MtlMatrix{Float32, Metal.PrivateStorage}(table.sin)
        )
    )
end

function lLLM._host(x::MtlArray)
    host = Array(x)
    Metal.unsafe_free!(x)
    return host
end
lLLM._cache_array(::MtlArray, dims...) = alloc(dims...)

# No synchronisation: a command buffer retains the buffers it uses, so a
# kernel that is still queued or running keeps the memory until it is done
# (Metal.jl 1.13, the Metal 3 command API; with Metal 4 `free` defers the
# release itself). This only drops one reference, so every wrapper of the
# buffer (reshape, view, reinterpret) has to be freed as well.
function lLLM._free!(A::MtlArray)
    Metal.unsafe_free!(A)
    return nothing
end
