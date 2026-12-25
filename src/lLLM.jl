"""
    lLLM

Open-weight LLMs on an Apple silicon Mac, in Julia. The core package runs
on the CPU with plain arrays (the reference implementation); loading
Metal.jl adds the GPU implementation. `lllm serve` (`serve.jl`,
`docs/protocol.md`) runs it as a process for a client such as sLLM.
Loading sLLM.jl still adds the in-process `local` backend, which the
process replaces.

See `docs/architecture.md` for the design and the contracts between
files.
"""
module lLLM

import JSON
using LinearAlgebra, Mmap, Random, Sockets, Unicode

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

include("serve.jl")

end # module lLLM
