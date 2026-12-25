# The `lllm` command (docs/protocol.md, section 7); `bin/lllm` runs it.
#
# Standard output belongs to the protocol of `lllm serve`, so it is claimed
# before anything else is loaded: Metal.jl and the compiler print warnings.
# `models` and `--version` do not load Metal.jl.

using lLLM

const cmd = try
    lLLM._parse_args(ARGS)
catch
    nothing
end

proto = stdout
gpu   = nothing
if cmd !== nothing && cmd.name == "serve"
    proto = lLLM._claim_stdout()
    if cmd.device != "cpu"
        try
            @eval using Metal
            global gpu = () -> Int(Metal.device().currentAllocatedSize)
        catch err
            if cmd.device == "metal"
                println(stderr, "lllm: Metal.jl did not load: ", err)
                exit(1)
            end
            @warn "Metal.jl did not load; using the CPU" exception = err
        end
    end
end

exit(lLLM.main(ARGS; output = proto, gpu_bytes = gpu))
