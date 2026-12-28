# Library reference

The exported names of `lLLM`, with their docstrings, in the order in which
a program meets them. The [User guide](guide.md) shows them in use, and
[Architecture](architecture.md) has the contracts between the files.

Token ids are 0-based, as in the model files, everywhere outside array
indexing.

```@docs
lLLM
```

## Finding and loading a model

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["store.jl", "config.jl", "model.jl"]
```

## The tokenizer

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["tokenizer.jl"]
```

## Conversations: messages, prompts and the parser

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["chat.jl", "templates.jl", "parser.jl"]
```

## Generating

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["generate.jl", "sampling.jl", "cache.jl"]
```

## The server

`lllm serve` is these functions behind a command line; see
[The `lllm serve` protocol](protocol.md).

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["serve.jl", "serve/server.jl", "serve/main.jl", "serve/wire.jl"]
```

## Quantized weights

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["quantize.jl"]
```

## Weights files

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["safetensors.jl"]
```

## Reference operations

The operations of the forward pass on the CPU, written to be checked
against: the GPU kernels are tested against them.

```@autodocs
Modules = [lLLM]
Private = false
Pages   = ["ops/reference.jl"]
```
