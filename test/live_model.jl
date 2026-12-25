# Qwen3-0.6B against `transformers` (float32, CPU): the logits at 1024
# recorded vocabulary indices and the 20 largest of every position, for
# the three prompts of make_model_fixtures.py.

using JSON

dir = model_dir("Qwen/Qwen3-0.6B")
@test dir !== nothing

if dir !== nothing
    model = load_model(dir)
    st    = open_safetensors(joinpath(FIXTURES, "model_cases_qwen3.safetensors"))
    index = JSON.parsefile(joinpath(FIXTURES, "model_cases_qwen3.json"))
    idx   = Int.(raw_tensor(st, "indices")) .+ 1
    worst = Ref(0f0)

    @test model.head === model.embed
    @test size(model.embed) == (1024, 151936)

    for name in ["p0", "p1", "p2"]
        @testset "$name" begin
            ids  = Int32.(raw_tensor(st, "$(name)_ids"))
            want = tensor(st, "$(name)_logits", Float32)       # (1024, T)
            top  = Int.(raw_tensor(st, "$(name)_top_ids")) .+ 1  # (20, T)
            vals = tensor(st, "$(name)_top_vals", Float32)
            @test length(ids) == index[name]["tokens"]

            got  = forward!(model, KVCache(model), ids; all_logits = true)
            @test size(got) == (151936, length(ids))
            diff  = maximum(abs, got[idx, :] - want)
            worst[] = max(worst[], diff)
            @info "largest difference at the recorded indices" name diff
            @test diff < 1e-3

            same_order = 0
            for t in eachindex(ids)
                mine = partialsortperm(got[:, t], 1:20; rev = true)
                @test sort(mine) == sort(top[:, t])
                @test maximum(abs, got[top[:, t], t] - vals[:, t]) < 1e-3
                # an order differing from PyTorch's is accepted only where
                # the values are within the tolerance of each other
                for r in 1:20
                    mine[r] == top[r, t] && continue
                    @test abs(vals[r, t] - got[mine[r], t]) < 1e-3
                end
                same_order += mine == top[:, t]
            end
            @info "positions with the same order of the 20 largest" name same_order positions = length(ids)

            last = forward!(model, KVCache(model), ids)
            @test maximum(abs, last - got[:, end]) < 1e-4
        end
    end
    @info "largest difference of all prompts" worst = worst[]
end
