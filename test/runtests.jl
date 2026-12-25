# Runs every test/test_*.jl, in sorted order, each in its own module with
# `Test` and `lLLM` loaded, inside one top-level testset. With LLLM_LIVE=1
# the test/live_*.jl files run too; they need the models named in
# docs/implementation.md in the Hugging Face cache.
#
# Arguments select files by substring:
#     julia --project=. test/runtests.jl tokenizer safetensors
#     Pkg.test("lLLM"; test_args = ["tokenizer"])

using Test
using lLLM

const LIVE     = get(ENV, "LLLM_LIVE", "") == "1"
const FIXTURES = joinpath(@__DIR__, "fixtures")

const TEST_FILES = let
    files = filter(readdir(@__DIR__)) do f
        endswith(f, ".jl") || return false
        return startswith(f, "test_") || (LIVE && startswith(f, "live_"))
    end
    if !isempty(ARGS)
        filter!(f -> any(a -> occursin(a, f), ARGS), files)
    end
    sort!(files)
end

@testset "lLLM" begin
    for file in TEST_FILES
        mod = Module(Symbol(chopsuffix(file, ".jl")))
        Core.eval(mod, :(using Test, lLLM))
        Core.eval(mod, :(const FIXTURES = $FIXTURES))
        @testset "$file" begin
            Base.include(mod, joinpath(@__DIR__, file))
        end
    end
end
