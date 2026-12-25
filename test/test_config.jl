const QWEN = joinpath(FIXTURES, "qwen3-0.6b")

function config_dir(f, config; generation = nothing)
    mktempdir() do dir
        write(joinpath(dir, "config.json"), config)
        generation === nothing ||
            write(joinpath(dir, "generation_config.json"), generation)
        f(dir)
    end
end

const MINIMAL = """{
    "model_type": "qwen3", "vocab_size": 100, "hidden_size": 64,
    "intermediate_size": 128, "num_hidden_layers": 2,
    "num_attention_heads": 4
}"""

@testset "Qwen3-0.6B" begin
    c = load_config(QWEN)
    @test c isa ModelConfig
    @test c.family            === :qwen3
    @test c.vocab_size        == 151936
    @test c.hidden_size       == 1024
    @test c.intermediate_size == 3072
    @test c.num_layers        == 28
    @test c.num_heads         == 16
    @test c.num_kv_heads      == 8
    @test c.head_dim          == 128
    @test c.rms_norm_eps      === 1.0f-6
    @test c.rope_theta        === 1.0e6
    @test c.max_positions     == 40960
    @test c.tie_embeddings    === true
    @test c.bos_token_id      === Int32(151643)
    @test c.eos_token_ids     == Int32[151645, 151643]
    @test c.eos_token_ids isa Vector{Int32}
    @test c.sampling == SamplingParams(
        temperature = 0.6, top_k = 20, top_p = 0.95
    )
    @test c.num_heads * c.head_dim != c.hidden_size
end

@testset "defaults" begin
    config_dir(MINIMAL) do dir
        c = load_config(dir)
        @test c.num_kv_heads   == 4
        @test c.head_dim       == 16
        @test c.rms_norm_eps   === 1.0f-6
        @test c.rope_theta     === 10000.0
        @test c.max_positions  == 2048
        @test c.tie_embeddings === false
        @test c.bos_token_id   === nothing
        @test c.eos_token_ids  == Int32[]
        @test c.sampling       == SamplingParams()
    end
    # explicit nulls count as missing
    config_dir("""{
        "model_type": "qwen3", "vocab_size": 100, "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "head_dim": null,
        "num_key_value_heads": null, "rope_scaling": null
    }""") do dir
        c = load_config(dir)
        @test c.head_dim == 16
        @test c.num_kv_heads == 4
    end
end

@testset "token ids" begin
    config_dir(
        replace(MINIMAL, "}" => """, "eos_token_id": 7, "bos_token_id": 3}""")
    ) do dir
        c = load_config(dir)
        @test c.eos_token_ids == Int32[7]
        @test c.bos_token_id === Int32(3)
    end
    config_dir(
        replace(MINIMAL, "}" => """, "eos_token_id": [7, 8]}""")
    ) do dir
        @test load_config(dir).eos_token_ids == Int32[7, 8]
    end
    # generation_config.json wins for eos, config.json for bos
    config_dir(
        replace(MINIMAL, "}" => """, "eos_token_id": 7, "bos_token_id": 3}""");
        generation = """{"eos_token_id": [9, 10], "bos_token_id": 4}"""
    ) do dir
        c = load_config(dir)
        @test c.eos_token_ids == Int32[9, 10]
        @test c.bos_token_id === Int32(3)
        @test c.sampling == SamplingParams()
    end
    config_dir(
        MINIMAL;
        generation = """{"temperature": 0.7, "min_p": 0.05, "bos_token_id": 4}"""
    ) do dir
        c = load_config(dir)
        @test c.bos_token_id === Int32(4)
        @test c.sampling == SamplingParams(temperature = 0.7, min_p = 0.05)
    end
end

@testset "errors" begin
    config_dir(replace(MINIMAL, "qwen3" => "llama")) do dir
        e = try
            load_config(dir)
        catch e
            e
        end
        @test e isa ArgumentError
        @test occursin("llama", e.msg)
        @test occursin("qwen3", e.msg)
    end
    config_dir(replace(MINIMAL, "\"model_type\": \"qwen3\", " => "")) do dir
        @test_throws ArgumentError load_config(dir)
    end
    config_dir(replace(MINIMAL, "\"vocab_size\": 100, " => "")) do dir
        @test_throws FormatError load_config(dir)
    end
    config_dir("{not json") do dir
        @test_throws FormatError load_config(dir)
    end
    config_dir("[1]") do dir
        @test_throws FormatError load_config(dir)
    end
    config_dir(MINIMAL; generation = "{not json") do dir
        @test_throws FormatError load_config(dir)
    end
    config_dir(replace(
        MINIMAL, "}" => """, "rope_scaling": {"rope_type": "yarn"}}"""
    )) do dir
        @test_throws ArgumentError load_config(dir)
    end
    config_dir(replace(
        MINIMAL, "}" => """, "rope_scaling": {"rope_type": "default"}}"""
    )) do dir
        @test load_config(dir) isa ModelConfig
    end
    mktempdir() do dir
        @test_throws ArgumentError load_config(dir)
    end
end

@testset "ModelConfig keywords" begin
    c = ModelConfig(
        vocab_size = 256, hidden_size = 64, intermediate_size = 128,
        num_layers = 2, num_heads = 4, num_kv_heads = 2, head_dim = 24
    )
    @test c.head_dim == 24
    @test c.num_kv_heads == 2
    @test c.family === :qwen3
    @test ModelConfig(
        vocab_size = 256, hidden_size = 64, intermediate_size = 128,
        num_layers = 2, num_heads = 4, bos_token_id = 5, eos_token_ids = [6]
    ).head_dim == 16
    @test_throws UndefKeywordError ModelConfig(vocab_size = 256)
end
