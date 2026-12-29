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

## Status

Early. What works today:

- the Qwen3 family (tested: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`, and
  quantized `Qwen/Qwen3-8B` and `Qwen/Qwen3-14B`), with the 16-bit weights
  as Hugging Face publishes them, or quantized by `lllm quantize` to 4, 5,
  6 or 8 bits;
- chat with reasoning and tool calls, a KV cache per conversation, sampling
  as the model recommends;
- on an M4 Max: Qwen3-4B answers at about 36 tokens per second (27 after a
  context of 6000 tokens) and reads a prompt at about 900 to 1200 tokens
  per second. Quantized to 5 bits it takes 2.6 GB instead of 7.5 and
  answers at about 80 tokens per second (53 after 6000 tokens); it reads
  a prompt at about 1100. At 5 bits Qwen3-8B answers at about 50 tokens per
  second in 5.9 GB of GPU memory, and Qwen3-14B at about 30 in 10.3 GB.

Not yet: other model families, images, several generations at once.
`docs/plan.md` has the roadmap.

## Quick start

You need an Apple silicon Mac and Julia 1.11 or later.

```julia
using Pkg
Pkg.add(url = "https://github.com/JBlaschke/lLLM.jl")
Pkg.add("Metal")        # the GPU; version 1.13 or later

using Metal, lLLM

dir   = download_model("Qwen/Qwen3-0.6B")    # 1.4 GB, into the Hugging Face cache
model = load_model(dir; device = :metal)
tok   = load_tokenizer(dir)
ctx   = Context(model)

messages = [ChatMessage(:user, "What is the capital of France?")]
prompt   = render_prompt(:qwen3, messages; thinking = false)
result   = generate(
    ctx, tok, encode(tok, prompt);
    max_tokens = 64, sampling = model.config.sampling, on_text = print
)
```

The command, from a checkout:

```sh
git clone https://github.com/JBlaschke/lLLM.jl
cd lLLM.jl
julia --project=app -e 'using Pkg; Pkg.instantiate()'
bin/lllm models
bin/lllm serve
```

`lllm` can also be built as a self-contained application that needs no
Julia and starts in half a second: [`docs/app.md`](docs/app.md).

## Documentation

The documents below are also a site, with a reference of the library's
functions: <https://jblaschke.github.io/lLLM.jl>.

| Document | What it is for |
|---|---|
| [`docs/guide.md`](docs/guide.md) | Using lLLM: installing, models, the library, the `lllm` command, sLLM, what to expect, what to do when something fails |
| [`docs/app.md`](docs/app.md) | The compiled `lllm`: installing it from a release, building it, how a release is made |
| [`docs/protocol.md`](docs/protocol.md) | The JSON lines that `lllm serve` speaks, for writing a client |
| [`docs/architecture.md`](docs/architecture.md) | How the code is laid out and the contracts between its files |
| [`docs/measurements.md`](docs/measurements.md) | Every speed and memory number, with how it was measured |
| [`docs/plan.md`](docs/plan.md) | The roadmap, the milestones and their results, open decisions |
| [`docs/implementation.md`](docs/implementation.md) | The work units the code was built in |
| [`bench/README.md`](bench/README.md) | Probes and benchmarks |

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
```

The suite runs offline, without a GPU and without a downloaded model, in
under a minute. The tests that need a model or the GPU are described in
`docs/guide.md`.

## Licence

MIT; see [`LICENSE`](LICENSE). The models have their own licences.
