# config.json and generation_config.json -> ModelConfig.
# The contract is docs/architecture.md, section 5.

export ModelConfig, load_config

"""
    ModelConfig(; kwargs...)

The hyperparameters of a model. The size fields have no defaults, the
others default as `load_config` does when the file lacks them.
"""
Base.@kwdef struct ModelConfig
    family::Symbol                 = :qwen3
    vocab_size::Int
    hidden_size::Int
    intermediate_size::Int
    num_layers::Int
    num_heads::Int
    num_kv_heads::Int              = num_heads
    head_dim::Int                  = hidden_size ÷ num_heads
    rms_norm_eps::Float32          = 1f-6
    rope_theta::Float64            = 10000.0
    max_positions::Int             = 2048
    tie_embeddings::Bool           = false
    bos_token_id::Union{Nothing, Int32} = nothing
    eos_token_ids::Vector{Int32}   = Int32[]
    sampling::SamplingParams       = SamplingParams()
end

const _FAMILIES = Dict{String, Symbol}("qwen3" => :qwen3)

function _read_json(path)
    try
        return JSON.parsefile(path)
    catch e
        e isa InterruptException && rethrow()
        throw(FormatError("$path: not valid JSON"))
    end
end

function _int_list(path, key, x)
    x === nothing && return Int32[]
    x isa Integer && return Int32[x]
    if x isa AbstractVector && all(v -> v isa Integer, x)
        return Int32.(x)
    end
    throw(FormatError("$path: \"$key\" is not an integer or a list of integers"))
end

"""
    load_config(dir) -> ModelConfig

Read `config.json` and, if present, `generation_config.json` of a model
directory. Raises `ArgumentError` for a missing `config.json` or an
unsupported `model_type`, `FormatError` for a malformed file or a
missing size field.
"""
function load_config(dir::AbstractString)
    path = joinpath(dir, "config.json")
    isfile(path) || throw(ArgumentError("no config.json in $dir"))
    cfg = _read_json(path)
    cfg isa AbstractDict || throw(FormatError("$path: not an object"))

    type = get(cfg, "model_type", nothing)
    if !(type isa AbstractString) || !haskey(_FAMILIES, type)
        throw(ArgumentError(
            "unsupported model_type $(repr(type)) in $path; " *
            "supported: $(join(sort!(collect(keys(_FAMILIES))), ", "))"
        ))
    end

    scaling = get(cfg, "rope_scaling", nothing)
    if scaling !== nothing
        kind = get(scaling, "rope_type", get(scaling, "type", "default"))
        kind == "default" || throw(ArgumentError(
            "$path: rope_scaling of type $(repr(kind)) is not supported"
        ))
    end

    function need(key)
        v = get(cfg, key, nothing)
        v isa Integer || throw(FormatError(
            "$path: \"$key\" is missing or not an integer"
        ))
        return Int(v)
    end
    opt(key, default) = something(get(cfg, key, nothing), default)
    num_heads = need("num_attention_heads")
    hidden    = need("hidden_size")

    sampling = SamplingParams()
    eos      = _int_list(path, "eos_token_id", get(cfg, "eos_token_id", nothing))
    bos      = get(cfg, "bos_token_id", nothing)
    gpath    = joinpath(dir, "generation_config.json")
    if isfile(gpath)
        gen = _read_json(gpath)
        gen isa AbstractDict || throw(FormatError("$gpath: not an object"))
        if haskey(gen, "eos_token_id")
            eos = _int_list(gpath, "eos_token_id", gen["eos_token_id"])
        end
        bos === nothing && (bos = get(gen, "bos_token_id", nothing))
        sampling = SamplingParams(
            temperature = Float64(get(gen, "temperature", 0.0)),
            top_k       = Int(get(gen, "top_k", 0)),
            top_p       = Float64(get(gen, "top_p", 1.0)),
            min_p       = Float64(something(get(gen, "min_p", nothing), 0.0))
        )
    end
    bos === nothing || bos isa Integer || throw(FormatError(
        "$path: \"bos_token_id\" is not an integer"
    ))

    return ModelConfig(;
        family            = _FAMILIES[type],
        vocab_size        = need("vocab_size"),
        hidden_size       = hidden,
        intermediate_size = need("intermediate_size"),
        num_layers        = need("num_hidden_layers"),
        num_heads         = num_heads,
        num_kv_heads      = Int(opt("num_key_value_heads", num_heads)),
        head_dim          = Int(opt("head_dim", hidden ÷ num_heads)),
        rms_norm_eps      = Float32(opt("rms_norm_eps", 1e-6)),
        rope_theta        = Float64(opt("rope_theta", 10000.0)),
        max_positions     = Int(opt("max_position_embeddings", 2048)),
        tie_embeddings    = Bool(opt("tie_word_embeddings", false)),
        bos_token_id      = bos === nothing ? nothing : Int32(bos),
        eos_token_ids     = eos,
        sampling          = sampling,
    )
end
