# Runs every test/test_*.jl, in sorted order, each in its own module with
# `Test` and `lLLM` loaded, inside one top-level testset. With LLLM_LIVE=1
# the test/live_*.jl files run too; they need the models named in
# docs/implementation.md in the Hugging Face cache.
#
# A file with "metal" in its name needs the GPU: it runs only with
# LLLM_METAL=1, in an environment that has Metal.jl, with `Metal` loaded:
#     LLLM_METAL=1 julia --project=bench test/runtests.jl metal
# (test_metal_*.jl use the tiny fixtures; live_metal_*.jl need LLLM_LIVE=1
# as well.)
#
# A file with "sllm" in its name needs sLLM.jl: it runs only with
# LLLM_SLLM=1, in an environment that has sLLM (test/env_sllm/setup.jl
# makes one), with `sLLM` imported:
#     LLLM_SLLM=1 julia --project=test/env_sllm test/runtests.jl sllm
#
# Arguments select files by substring:
#     julia --project=. test/runtests.jl tokenizer safetensors
#     Pkg.test("lLLM"; test_args = ["tokenizer"])

using Test
using lLLM

const LIVE     = get(ENV, "LLLM_LIVE", "") == "1"
const METAL    = get(ENV, "LLLM_METAL", "") == "1"
const SLLM     = get(ENV, "LLLM_SLLM", "") == "1"
const FIXTURES = joinpath(@__DIR__, "fixtures")

METAL && @eval using Metal
SLLM  && @eval import sLLM

const TEST_FILES = let
    files = filter(readdir(@__DIR__)) do f
        endswith(f, ".jl") || return false
        occursin("metal", f) && !METAL && return false
        occursin("sllm", f)  && !SLLM  && return false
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
        METAL && occursin("metal", file) && Core.eval(mod, :(using Metal))
        SLLM  && occursin("sllm", file)  && Core.eval(mod, :(import sLLM))
        Core.eval(mod, :(const FIXTURES = $FIXTURES))
        @testset "$file" begin
            Base.include(mod, joinpath(@__DIR__, file))
        end
    end
end
