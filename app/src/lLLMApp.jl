# The compiled `lllm`: what app/lllm.jl does from a checkout, with lLLM and
# Metal.jl in the system image. docs/app.md describes the build.
module lLLMApp

using lLLM
using Metal

export julia_main

# The GPU works when Metal.jl says so; a failing query is "no".
function _gpu_works()
    try
        return Metal.functional()
    catch
        return false
    end
end

"""
    command(args) -> Int

The `lllm` command line `args`; the exit code. Standard output belongs to
the protocol of `serve`, so it is claimed before the GPU is asked
anything. `--device cpu` never calls into Metal.jl.
"""
function command(args)
    cmd = try
        lLLM._parse_args(args)
    catch
        nothing
    end
    proto = stdout
    gpu   = nothing
    if cmd !== nothing && cmd.name == "serve"
        proto = lLLM._claim_stdout()
        if cmd.device == "metal" && !_gpu_works()
            println(stderr, "lllm: no working GPU (Metal.functional() is false)")
            return 1
        end
        if cmd.device == "auto" && !_gpu_works()
            @warn "no working GPU; using the CPU"
            args = [args; "--device"; "cpu"]
        elseif cmd.device != "cpu"
            gpu = () -> Int(Metal.device().currentAllocatedSize)
        end
    end
    return lLLM.main(args; output = proto, gpu_bytes = gpu)
end

function julia_main()::Cint
    try
        return Cint(command(ARGS))
    catch err
        println(stderr, "lllm: ", sprint(showerror, err))
        return 1
    end
end

end # module lLLMApp
