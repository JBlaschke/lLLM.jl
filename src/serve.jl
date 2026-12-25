# `lllm serve`: lLLM as a process that a client talks to over standard
# input and output (docs/protocol.md; docs/architecture.md, section 17).

export serve, serve_connect

include("serve/wire.jl")
include("serve/server.jl")
include("serve/main.jl")
