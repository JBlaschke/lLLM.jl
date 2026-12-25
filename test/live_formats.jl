@testset "Qwen3-0.6B in the cache" begin
    @test "Qwen/Qwen3-0.6B" in list_models()
    dir = model_dir("Qwen/Qwen3-0.6B")
    @test dir !== nothing

    config = load_config(dir)
    @test config.hidden_size == 1024
    @test config.num_layers == 28
    @test config.eos_token_ids == Int32[151645, 151643]

    w = open_weights(dir)
    @test length(keys(w)) == 311
    norm = tensor(w, "model.norm.weight", Float32)
    @test length(norm) == 1024
    @test all(isfinite, norm)

    emb = w["model.embed_tokens.weight"]
    @test emb.dtype == :BF16
    @test emb.shape == [config.vocab_size, config.hidden_size]
    raw = raw_tensor(w, "model.embed_tokens.weight")
    @test size(raw) == (config.hidden_size, config.vocab_size)
    @test eltype(raw) == UInt16
    @test pointer(raw) == pointer(
        w.files[1].data, emb.offset + 1
    )

    q = w["model.layers.0.self_attn.q_proj.weight"]
    @test q.shape == [config.num_heads * config.head_dim, config.hidden_size]
end
