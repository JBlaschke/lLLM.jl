# A small Qwen3 model with random weights, written as a model directory.
# Shared by precompile_app.jl and smoke.jl (both `include` it): neither may
# need a downloaded model. The tokenizer is the tiny one of test/fixtures.
#
# `dtype = :bf16` writes bfloat16 files like the real models, which the GPU
# kernels read as `Core.BFloat16`; `:f32` is what test/fixtures uses.

using lLLM: JSON
using Random

function _bf16(x::AbstractArray{Float32})
    return [UInt16(reinterpret(UInt32, v) >> 16) for v in x]
end

function _write_tensors(path, tensors)
    names = sort!(collect(keys(tensors)))
    header = Dict{String, Any}()
    offset = 0
    for name in names
        a      = tensors[name]
        nbytes = length(a) * sizeof(eltype(a))
        dtype  = eltype(a) == UInt16 ? "BF16" : "F32"
        header[name] = Dict(
            "dtype"        => dtype,
            "shape"        => collect(reverse(size(a))),
            "data_offsets" => [offset, offset + nbytes]
        )
        offset += nbytes
    end
    text = JSON.json(header)
    text *= " "^mod(-ncodeunits(text), 8)
    open(path, "w") do io
        write(io, htol(UInt64(ncodeunits(text))))
        write(io, text)
        for name in names
            write(io, tensors[name])
        end
    end
    return path
end

"""
    write_model(dir; tokenizer, dtype = :f32, hidden = 64, heads = 4,
        kv_heads = 2, head_dim = 24, inter = 32, layers = 2,
        vocab = 1012, max_positions = 512, seed = 1) -> dir

Writes `config.json`, `model.safetensors` and `tokenizer.json` (copied from
the directory `tokenizer`) to `dir`. `vocab` must be the tokenizer's size.
End token: <|im_end|> of the tiny tokenizer (1002).
"""
function write_model(
            dir; tokenizer, dtype = :f32, hidden = 64, heads = 4,
            kv_heads = 2, head_dim = 24, inter = 32, layers = 2,
            vocab = 1012, max_positions = 512, seed = 1
        )
    mkpath(dir)
    rng = Xoshiro(seed)
    cfg = Dict{String, Any}(
        "architectures"           => ["Qwen3ForCausalLM"],
        "model_type"              => "qwen3",
        "head_dim"                => head_dim,
        "hidden_size"             => hidden,
        "intermediate_size"       => inter,
        "max_position_embeddings" => max_positions,
        "num_attention_heads"     => heads,
        "num_hidden_layers"       => layers,
        "num_key_value_heads"     => kv_heads,
        "rms_norm_eps"            => 1e-6,
        "rope_theta"              => 1000000.0,
        "tie_word_embeddings"     => true,
        "vocab_size"              => vocab,
        "eos_token_id"            => 1002
    )
    write(joinpath(dir, "config.json"), JSON.json(cfg))
    cp(
        joinpath(tokenizer, "tokenizer.json"),
        joinpath(dir, "tokenizer.json"); force = true
    )
    weight(dims...) = let x = 0.05f0 * randn(rng, Float32, dims...)
        dtype == :bf16 ? _bf16(x) : x
    end
    ones_(n) = ones(Float32, n)
    t = Dict{String, Any}(
        "model.embed_tokens.weight" => weight(hidden, vocab),
        "model.norm.weight"         => ones_(hidden)
    )
    for i in 0:layers - 1
        p = "model.layers.$i."
        t[p * "input_layernorm.weight"]          = ones_(hidden)
        t[p * "post_attention_layernorm.weight"] = ones_(hidden)
        t[p * "self_attn.q_norm.weight"]         = ones_(head_dim)
        t[p * "self_attn.k_norm.weight"]         = ones_(head_dim)
        t[p * "self_attn.q_proj.weight"] = weight(hidden, heads * head_dim)
        t[p * "self_attn.k_proj.weight"] = weight(hidden, kv_heads * head_dim)
        t[p * "self_attn.v_proj.weight"] = weight(hidden, kv_heads * head_dim)
        t[p * "self_attn.o_proj.weight"] = weight(heads * head_dim, hidden)
        t[p * "mlp.gate_proj.weight"]    = weight(hidden, inter)
        t[p * "mlp.up_proj.weight"]      = weight(hidden, inter)
        t[p * "mlp.down_proj.weight"]    = weight(inter, hidden)
    end
    _write_tensors(joinpath(dir, "model.safetensors"), t)
    return dir
end
