# Qwen3-0.6B on the GPU (bfloat16 weights, Float32 arithmetic) against the
# logits `transformers` recorded in float32 (see live_model.jl).

using JSON

Metal.allowscalar(false)

dir = model_dir("Qwen/Qwen3-0.6B")
@test dir !== nothing

if dir !== nothing
    model = load_model(dir; device = :metal)
    st    = open_safetensors(
        joinpath(FIXTURES, "model_cases_qwen3.safetensors")
    )
    index = JSON.parsefile(joinpath(FIXTURES, "model_cases_qwen3.json"))
    idx   = Int.(raw_tensor(st, "indices")) .+ 1
    worst = Ref(0f0)
    tol   = 2f-2

    @test model.head === model.embed
    @test model.embed isa MtlMatrix{Core.BFloat16}
    @test size(model.embed) == (1024, 151936)

    for name in ["p0", "p1", "p2"]
        @testset "$name" begin
            ids  = Int32.(raw_tensor(st, "$(name)_ids"))
            want = tensor(st, "$(name)_logits", Float32)
            top  = Int.(raw_tensor(st, "$(name)_top_ids")) .+ 1
            vals = tensor(st, "$(name)_top_vals", Float32)
            @test length(ids) == index[name]["tokens"]

            got  = Array(forward!(
                model, KVCache(model), ids; all_logits = true
            ))
            @test size(got) == (151936, length(ids))
            diff = maximum(abs, got[idx, :] - want)
            worst[] = max(worst[], diff)
            @info "largest difference at the recorded indices" name diff
            @test diff < tol

            for t in eachindex(ids)
                mine = partialsortperm(got[:, t], 1:5; rev = true)
                for r in 1:5
                    mine[r] == top[r, t] && continue
                    gap = abs(vals[r, t] - got[mine[r], t])
                    gap < tol || @info(
                        "top 5 differ", name, t, r, gap,
                        mine = mine[r], want = top[r, t]
                    )
                    @test gap < tol
                end
                @test maximum(abs, got[top[1:5, t], t] - vals[1:5, t]) < tol
            end

            last = Array(forward!(model, KVCache(model), ids))
            @test maximum(abs, last - got[:, end]) < 1e-3
        end
    end
    @info "largest difference of all prompts" worst = worst[]
end
