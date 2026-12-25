"""
    lLLM

Open-weight LLMs on an Apple silicon Mac, in Julia. The core package runs
on the CPU with plain arrays (the reference implementation); loading
Metal.jl adds the GPU implementation, loading sLLM.jl adds the `local`
backend.

See `docs/architecture.md` for the design and the contracts between
files.
"""
module lLLM

import JSON
using LinearAlgebra, Mmap, Random, Unicode

include("safetensors.jl")
include("sampling.jl")
include("config.jl")
include("store.jl")

include("tokenizer.jl")
include("chat.jl")
include("templates.jl")
include("parser.jl")

include("ops/reference.jl")
include("cache.jl")
include("model.jl")
include("generate.jl")

end # module lLLM
