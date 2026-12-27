# lLLM.jl

LLMs on your (l)ocal machine. lLLM runs open-weight language models on an
Apple silicon Mac, in Julia, on the GPU through
[Metal.jl](https://github.com/JuliaGPU/Metal.jl): no Python, no C++ and no
container at run time.

It is three things:

- a Julia library: load a model, render a chat prompt, generate, and parse
  reasoning and tool calls out of the stream;
- a command, `lllm`, whose `lllm serve` holds the models and the GPU for
  any number of conversations and talks JSON lines to a client;
- through that command, the `local` backend of sLLM.jl, which offers the
  models on OpenAI and Anthropic endpoints to tools such as opencode.

The code is at <https://github.com/JBlaschke/lLLM.jl>.

## Where to start

| If you want to | Read |
|---|---|
| install lLLM, get a model, and use it | [User guide](guide.md) |
| run `lllm` on a Mac without Julia, or build a release | [The compiled `lllm`](app.md) |
| look up a function of the library | [Library reference](api.md) |
| write a client for `lllm serve` | [The `lllm serve` protocol](protocol.md) |
| change lLLM | [Architecture](architecture.md), then [Plan](plan.md) |
| know how fast it is, and how that was measured | [Measurements](measurements.md) |

## Status

Early. What works today:

- the Qwen3 family (tested: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`), with the
  16-bit weights as Hugging Face publishes them;
- chat with reasoning and tool calls, a KV cache per conversation, sampling
  as the model recommends;
- on an M4 Max: Qwen3-4B answers at about 36 tokens per second (27 after a
  context of 6000 tokens) and reads a prompt at about 900 to 1200 tokens
  per second.

Not yet: quantized weights (so a model needs about the size of its file in
memory), other model families, images, several generations at once.

## The pages under "Development"

They are the working documents of the project, written for the people and
the agents who change the code, and shown here as they are in the
repository. They name each other, and files of the repository, by path.
