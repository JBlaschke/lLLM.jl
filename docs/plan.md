# lLLM.jl: plan

lLLM runs open-weight LLMs on an Apple silicon Mac, in Julia, on the GPU
through Metal.jl, with no container, no Python and no C++ at run time. It
is a library first, and it plugs into sLLM.jl as a third backend next to
`claude` and `codex`, so that `sllm serve` offers local models through
the same OpenAI and Anthropic endpoints.

Status: milestones 0 to 3b are done (section 4), and of milestone 7 the
compiled `lllm` and the documentation for users. Milestone 4 is done
(decision 3 of section 7 is taken: lLLM quantizes from safetensors): the
unit `quant` is merged, with `lllm quantize`, the file format, the GPU
kernels and their tests; the default is 5 bits. At 5 bits the 4B decodes
2.2 times as fast as at 16 bits, the 8B decodes at 46 to 51 tok/s and the
14B fits in 10.3 GiB of GPU memory (`docs/measurements.md`, section 10).
Prefill of a quantized model runs at 93 % of the 16-bit rate.
The contracts
between files are in `docs/architecture.md`, the work units in
`docs/implementation.md`.

## 1. Is Julia possible? Yes

### What was measured

On this machine (M4 Max, 32 GPU cores, 36 GB, macOS 26.7.3, Julia 1.13.4,
Metal.jl 1.13.0), with `bench/feasibility_probe.jl`, best of 10 runs,
other applications running:

| Probe | Result |
|---|---|
| Matrix-vector product, `Float16`, 16384x4096, 8 matrices (1 GB) | 372 GB/s of weights |
| The same, `Float32` (1 GB) | 374 GB/s |
| The same with a 25-line kernel written in Julia (`@metal`) | 294 GB/s `Float16`, 287 GB/s `Float32` |
| Matrix-matrix product, 16384x4096 times 4096x512 | 12.0 TFLOP/s `Float16`, 11.1 TFLOP/s `Float32` |
| 1000 small broadcasts, one synchronize | 3.1 us per launch |
| 500 small matrix-vector products, one synchronize | 6.7 us per launch |

Generating one token reads every weight once, so the first row bounds the
decode rate: weights in GB divided into 372 GB/s. Processing a prompt
costs about 2 FLOP per weight per token, so the fourth row bounds prefill.

| Model, weights | Decode bound | Prefill bound |
|---|---|---|
| 0.6B, 16-bit, 1.2 GB | 310 tok/s (launch overhead will bind first) | about 10,000 tok/s |
| 4B, 16-bit, 8 GB | 46 tok/s | about 1,500 tok/s |
| 8B, 16-bit, 16 GB | 23 tok/s | about 750 tok/s |

These are ceilings for the matrix products alone. A real engine reaches a
fraction of them: TileInfer.jl (below) reports 73 % to 88 % of the same
kind of bound on an NVIDIA card after its kernels were fused.

### What this shows

- The library products are fast enough: the memory rate is close to what
  the hardware has, and a launch costs microseconds, so a decode step of
  a few hundred kernels spends about 1 to 3 ms on launches.
- A kernel written in plain Julia reaches 79 % of the library's rate
  without tuning. That matters because quantized weights, fused
  normalisation and attention over a cache have no library call: they
  must be Julia kernels.
- Metal.jl must be 1.13. The default environment of this machine resolves
  Metal.jl 1.9.3, and the same probes there gave 70 GB/s and 1.1 TFLOP/s:
  5 and 11 times slower, and slower than the CPU (167 GB/s with OpenBLAS,
  10 threads). This is also why Jjama3.jl's README says sampling is
  slower with Metal than on the CPU.

### Milestone 0: measured afterwards

`docs/measurements.md` has the numbers and what was tried; the probes
are `bench/probe_q4.jl`, `bench/probe_mmap.jl` and `bench/probe_bf16.jl`.

| Probe | Result |
|---|---|
| Matrix-vector product with 4-bit weights, a kernel in Julia, groups of 64 | 5.9e11 to 6.3e11 weights/s (330 to 360 GB/s of packed weights), against 1.84e11 for the `Float16` library product |
| The same, as a decode bound for an 8B model | 72 to 77 tok/s; the gate was 25, the target of milestone 4 is 40 |
| A memory-mapped file as an `MtlArray` (`unsafe_wrap`) | no copy, no page alignment needed, tensors at any offset that is a multiple of the element size; same product rate as a copied array; 22 MB added to the process instead of 1 GB |
| A kernel that reads bfloat16 weights and converts as it goes | 1.84e11 weights/s, the rate of the `Float16` library product |

So the gate is passed: the 4-bit kernel reads at about the memory rate
of the machine, which makes it three times as fast per weight as
16-bit weights. A safetensors file can be used where it lies, also a
bfloat16 one, without a converted copy on disk or in memory.

### What is still not measured

- Attention over a growing cache, and a whole decode step. The numbers
  above are for the matrix products alone.
- Small matrices, the vocabulary projection, batches above one.
- A weights file that is not yet in the page cache, and behaviour when
  memory is short.
- Metal.jl inside `sllm` itself. A stand-in application built with
  PackageCompiler and the settings of `sllm` works, also moved and
  without `~/.julia` (`docs/measurements.md`, section 4): same product
  rate, start in 0.35 s, about 0.5 GB larger. The Comonicon build of
  `sllm` with lLLM in it has not been made, and since milestone 3b it
  is not needed: lLLM runs as its own process.

### What exists already

Read from the projects' own pages on 25 December 2026; none was run.

| Project | What it is | Use for lLLM |
|---|---|---|
| Metal.jl 1.13 | GPU arrays and kernels; own matrix kernels, Metal 4 tensor operations, `MPS.topk`, a FlashAttention example | the one heavy dependency |
| TileInfer.jl | "a single-GPU LLM inference engine in Julia", with paged cache, continuous batching, prefix cache, speculative decoding, OpenAI server; NVIDIA only (cuTile.jl); MIT | the closest blueprint; its documentation maps its layers to vLLM's |
| HuggingFaceTransformers.jl | Flux layers for many architectures, safetensors and GGUF, tokenizers, chat templates, Metal; unregistered, one author | reference for formats and parity tests; possible dependency (decision 1) |
| Jjama3.jl | Llama 3 and Qwen 2.5 in Flux; tokenizer through Python | reference only |
| LlamaCpp.jl | Julia interface to llama.cpp | the fallback that is not pure Julia |
| mlx-c (LayaMLX is a Julia precedent) | Apple's MLX through its C API | second fallback |

So nobody has the Metal counterpart of TileInfer.jl, and the pieces it
needs are there.

## 2. Scope

In scope, in this order: decoder-only text models of the Llama family
(RMSNorm, rotary positions, grouped-query attention, SwiGLU), starting
with Qwen3; weights from Hugging Face safetensors, then quantized; chat
with tools; streaming; one Mac, one GPU.

Out of scope until the rest works: training and gradients, images and
audio, mixture-of-experts models, several machines, Linux or NVIDIA
(the CPU reference path runs anywhere, slowly).

What "like vLLM" means here: sLLM already is the API server, so lLLM is
the engine under it. From vLLM it takes the cache of keys and values
shared between requests, continuous batching, prefix caching and
constrained output, in milestones 5 and 6, after one request at a time
works well.

## 3. Design

```
lLLM.jl/
    src/
        lLLM.jl             module root: includes only
        safetensors.jl      reader and writer (header JSON + mapped tensors)
        store.jl            model directories (Hugging Face cache), download
        config.jl           config.json -> ModelConfig
        tokenizer.jl        byte-level BPE from tokenizer.json;
                            incremental, UTF-8-safe detokenizer
        chat.jl             chat messages, tool calls, tools
        templates.jl        chat formats per family
        parser.jl           generated text -> text, reasoning, tool calls
        ops/reference.jl    every operation on Array, Float32: the truth
        cache.jl            key/value cache
        model.jl            weights and layers as plain structs
        sampling.jl         temperature, top-k, top-p, min-p, seed
        generate.jl         a conversation's context; generation, stop
        serve.jl, serve/    the server behind `lllm serve` (milestone 3b)
        constrain.jl        JSON schema -> token masks (milestone 5)
        engine.jl           one GPU task, queue, batching (milestone 6)
        quantize.jl         4, 5, 6 and 8-bit weights (milestone 4)
    ext/
        lLLMMetalExt.jl     the operations on MtlArray: library products
                            and Julia kernels (fused norm, rotary
                            positions, attention over the cache,
                            quantized products)
    app/  bin/              the `lllm` command and its environment
    test/  bench/  docs/
```

Principles:

- **Two implementations of every operation**, as in TileInfer.jl: a
  reference on `Array` in `Float32`, simple enough to check by reading,
  and the Metal one, tested against it. The reference is also what runs
  in CI and on a machine without a GPU.
- **Parity before speed.** The reference is checked against logits
  recorded once from Python `transformers` (fixtures made by hand with
  `uv run`; Python is never needed to run or test lLLM).
- **Few dependencies.** JSON, and `Mmap`, `Downloads`, `SHA` from the
  standard library. Metal.jl is a weak dependency: the GPU operations
  are a package extension that loads with `using Metal`, so the core
  loads and is tested on any machine. Safetensors is an 8-byte length, a JSON
  header and raw tensors, about a hundred lines. No Flux: nothing here
  differentiates.
- **Chat templates are written in Julia per model family**, each tested
  against the output of the model's own Jinja template. A Jinja
  interpreter is a large dependency for four or five formats.
- **Same code style and rules as sLLM** (`AGENTS.md`, offline unit suite,
  live tests behind an environment variable).

### The sLLM backend

sLLM's `local` backend is part of sLLM, not of lLLM. It loads no model:
it runs `lllm serve` as a process, or accepts one that the user started
(`lllm serve --connect`), and talks to it in JSON lines
(`docs/protocol.md`). lLLM does not depend on sLLM. Milestone 3 first
had the backend as an extension of lLLM inside the sLLM process;
milestone 3b replaced it and the extension is removed.

| sLLM | lLLM |
|---|---|
| `open_session(b, spec)` | nothing: a session is a name, and the model loads on the first `generate` |
| `spec.system`, `spec.history`, `spec.tools` | sent whole with every `generate`; rendered with the chat template |
| `spec.effort` | thinking on or off (`minimal` turns it off) |
| `send!` in `:idle` / `:awaiting_tools` | one `generate`; the session's cache holds the common prefix, so only the new tokens are computed |
| `TextDelta`, `ReasoningDelta`, `ToolCall*` | lines of the stream, from the stream parser (`<think>`, `<tool_call>`) |
| `MessageEnd(:tool_use)` | the parser saw calls; status `:awaiting_tools` |
| `Usage` | exact; `cache_read_tokens` are the tokens already in the cache |
| `interrupt!`, `close` | `cancel`, checked between tokens; `release` frees the cache |
| `check(b)` | `lllm --version`, and who listens on the socket |
| `list_models(b)` | `models` (or `lllm models --json`), as `local/<org>/<name>` |

sLLM's suspended sessions fit a local model well: a session that waits
for tool results keeps its cache, so the next request of an agent loop
only processes the new tool results. That is the prefix cache of other
engines, per conversation, for nothing.

Unlike the CLIs, this backend can enforce the turn options: `stop` and
`max_output_tokens` exactly, `tool_choice` and `response_schema` through
constrained decoding (milestone 5).

The conversations are sLLM's; the weights, the GPU and the KV caches are
lLLM's. The caches have a budget (`memory_gb`): beyond it the least
recently used session that is not running loses its cache, and the next
request for it prefills the conversation again.

Configuration in sLLM (all keys in its `docs/configuration.md`; the
table alone turns the backend on):

```toml
[backends.local]
memory_gb         = 8        # the KV caches of all sessions
max_context       = 32768
idle_stop_seconds = 300      # stop an `lllm serve` that sLLM started
autostart         = true     # false: only an `lllm serve --connect`
```

## 4. Milestones

Each ends with something that runs and a number that is recorded.

**0. Probes (done, gate passed; see section 1).** A 4-bit matrix-vector kernel in Julia, measured in
tokens per second for an 8B model; zero-copy mapping of a weights file;
Metal.jl in a PackageCompiler application. *Gate:* if the 4-bit kernel
stays under about 25 tok/s equivalent for 8B, the larger models are not
worth doing in pure Julia; continue with 16-bit models up to 4B or 8B
only, or take a fallback (section 6).

**1. Correct on the CPU (done).** Safetensors, tokenizer, Qwen3-0.6B forward
pass in the reference operations, a cache, greedy generation. *Done
when* logits match `transformers` to about 1e-4 and the tokenizer
matches on a test corpus. *Result:* the logits of Qwen3-0.6B are within
4.8e-4 of `transformers` on three prompts (247 positions) with the same
20 largest tokens in the same order; greedy generation of 48 tokens
equals `transformers` token for token on two prompts; the tokenizer
matches on every recorded case but three, which are characters that the
two regex libraries classify differently (U+180E, two letters of
Unicode 16). On the CPU the reference decodes at about 20 tokens per
second on a quiet machine.

**2. On the GPU (done).** The same in `Float16` on Metal with library products
first, then fused kernels. *Done when* Qwen3-0.6B and Qwen3-4B decode at
half their bound or better (0.6B: 100 tok/s; 4B: 23 tok/s) and results
match the reference. *Result* (`docs/measurements.md`, section 5):
Qwen3-0.6B decodes at 135 tok/s and prefills 2000 tokens at 1800 tok/s;
Qwen3-4B decodes at 34 tok/s and prefills at 400 to 500 tok/s. The
logits of the 0.6B are within 2.3e-4 of `transformers`, and greedy
generation equals it token for token. The weights are the bfloat16 file
as it lies, mapped and not copied, and everything computed is `Float32`,
in kernels written in Julia; nothing is fused yet. The 0.6B is limited
by the number of kernel launches (about 560 a step), the 4B by memory
traffic (290 of about 370 GB/s).

**3. An sLLM provider (done).** The extension, the chat template, the stream
parser for tool calls and reasoning, stop conditions, usage, the three
sLLM changes. *Done when* `sllm ask local/...` answers and one opencode
run with a tool call completes on a 4B model. *Result*
(`docs/measurements.md`, section 6): with `using Metal, lLLM, sLLMApp`
in a development environment, `sllm models`, `doctor` and `ask` work on
the GPU, and `opencode run` against `sllm serve` read a file with its
`read` tool and answered from it on Qwen3-4B, twice. The sLLM changes
are merged there (`4441723`); the extension itself was replaced in
milestone 3b and is removed. Found
on the way: opencode's first request is about 6200 tokens and takes 50 s
on the 4B, because prefill and decode both slow down with the length of
the context; and a forward pass leaves its temporary GPU arrays to the
garbage collector, several GB for each 512 tokens on the 4B. Both are
the subject of 3a.

**3a. Long contexts (done).** Added after milestone 3 showed that an
agent's first request, about 6200 tokens, took 50 s on the 4B and that
a forward pass left its temporary GPU arrays to the collector. *Result*
(`docs/measurements.md`, section 7): the temporaries are freed when the
pass is done with them, so the allocated GPU memory is the weights plus
the caches and nothing else; on the 4B at 6000 tokens the prefill went
from 241 to 870 tok/s and the decode after it from 19.5 to 27 tok/s; the
same opencode request now takes 17 s. Open: a 16-bit KV cache (decode
after 6000 tokens is still slower than after 180: 27 against 36 tok/s),
and a prefix shared between conversations (a new conversation prefills
the same system prompt and tools again).

**3b. lLLM as a process (done).** Decided with the user after
milestone 3a: sLLM must not carry the weight of hosting models. The
in-process extension of milestone 3 needs lLLM and Metal.jl inside the
compiled `sllm`, which has never been built, and puts GPU faults into the
server that the other backends go through. Instead lLLM runs as one
process for all sessions, `lllm serve`, and sLLM's `local` backend
starts it and talks to it over standard input and output, as it does
with `claude` and `codex` (`docs/protocol.md`). The conversations stay
in sLLM; the weights, the GPU and the KV caches are lLLM's, so a child
that was stopped or has died is started again without loss. The user
also asked that lLLM can be restarted more often than sLLM: sLLM listens
on a Unix socket, and an `lllm serve --connect` that the user starts
connects to it at any time and replaces the one in use (section 9 of the
protocol). *Done when*
opencode runs on Qwen3-4B through the compiled `sllm` and a child it
started, at the speed of section 7 of the measurements. Then the
extension `ext/lLLMsLLMExt/`, its tests and `test/env_sllm` are removed.
This settles decision 4 of section 7 (not in the executable) and takes
the packaging part of milestone 7. *Result* (`docs/measurements.md`,
section 8): sLLM's side is merged there (`fe87647`) and the user built
`sllm` from it. Through that build and a child it started, opencode on
Qwen3-4B read a file with its `read` tool and answered from it, three
times of three, at the speed of `sllm` from source, which is that of
section 7. With `sllm` from source the same worked through an `lllm
serve --connect` and across a restart of `lllm`. The extension, its
tests, `test/env_sllm` and the weak dependency `sLLM` are removed. Found
on the way: a compiled Julia application gives its children its own load
path and depot, which `bin/lllm` now drops. Open: `lllm serve` frees
nothing on SIGTERM and prints Julia's backtrace; a turn that sLLM
interrupts loses tool calls the client may have seen.

**4. Quantized weights (done).** 4, 5, 6 and 8 bits, quantized by lLLM from the
safetensors files and stored as a model of its own (decision 3; unit
`quant` of `docs/implementation.md`). The scheme is the one of the
milestone 0 probe: for each output, groups of 64 inputs, each with a
scale and an offset, 4.5, 5.5, 6.5 or 8.5 bits a weight (5 bits is the
default: at 4 bits the 4B changes the most likely token at 1 position in
7, `docs/measurements.md` section 10). *Done when* an 8B model
at 5 bits decodes at 40 tok/s or better and a 14B model fits. Qwen3-8B
at 5 bits decodes at 46 to 51.5 tok/s after a short prompt (38 after
6000 tokens) in 5.9 GiB; Qwen3-14B at 5 bits takes 9.5 GiB after loading
and 10.3 GiB with a context of 2000 tokens, and decodes at 28 to 31 tok/s
(21 after 6000 tokens). Prefill of a quantized model was at 70 % of the
16-bit rate and is at 93 % (the weights are expanded to `Float16` for
every chunk; the kernel that does it now writes a group in each thread).
Open: the scratch array of that expansion is kept until the model is
freed.

**5. Constrained output.** JSON schema to token masks; `tool_choice` and
`response_schema` enforced; tool-call arguments always valid JSON.

**6. Serving.** Several sessions generating at once (continuous
batching), a prefix cache across sessions (the system prompt and tools of
an agent are the same in every conversation), the memory budget.
Optionally speculative decoding.

**7. Packaging.** Not in the `sllm` executable (milestone 3b, which also
did `sllm doctor` and the live tests). *Compiled `lllm` (done, unit
`app`):* a PackageCompiler bundle with Metal.jl and the GPU kernels in the
image, built by `app/build.jl`, released by `.github/workflows/release.yml`;
it starts in 0.4 s instead of 0.75 s, is ready for requests in 0.4 s
instead of 2.5 s, and the first generation of a process takes 0.9 s instead
of 6.9 s (`docs/app.md`, section 9 of the measurements). The workflows have
not run on GitHub. *Documentation for users (done):* `README.md` and
`docs/guide.md`. *Left:* a command to download a model, signing and
notarisation, other platforms.

**8. Quantized files of others.** Read GGUF and MLX files, so that a
4-bit model can be downloaded as it is, without the 16-bit file (5 GB
instead of 16 GB for an 8B model), and the many models published in
these formats can be used. The last milestone, by the user's decision:
it adds file formats and nothing the engine needs. MLX's usual 4-bit
form appears to be the scheme of milestone 4 (groups of 64, a scale and
an offset each), which would make its reader small; GGUF has many
quantization types, each needing a kernel or a conversion when the file
is loaded. Neither was checked against a file yet.

Milestone 3 comes before 4 so that the whole path, from opencode to the
GPU, exists early with a small model, and later work is measured in use.

## 5. Risks

| Risk | Consequence | Answer |
|---|---|---|
| 4-bit kernel is slow | models above 8B impractical | milestone 0 gate; Metal 4 tensor operations take `Int8` inputs, so 8-bit has a library path |
| Prefill of an agent's first request | opencode sends 10,000 to 20,000 tokens of system prompt and tools; at the bound an 8B model needs 15 to 25 s for the first answer | prefix cache across sessions (milestone 6); possibly kept on disk |
| Disk space | this machine has 8.6 GB free: Qwen3-4B at 16 bits (8 GB) does not fit | free space before milestone 2; small models until then |
| Memory | 36 GB shared with everything else; weights + caches must stay well below it | the backend's budget; one model loaded at a time at first |
| Quality of small models | a 4B or 8B model calls tools far less reliably than Claude or GPT | constrained output; state it in the documentation; this is not a replacement for the subscription backends |
| Metal.jl in a compiled app | the backend only under `julia --project` | milestone 0 probe; settled in milestone 3b: `sllm` is without it, and `lllm` runs from Julia (`bin/lllm`) |
| First-use latency | Julia compiles kernels in each new process: seconds before the first token | a precompile workload; measure in milestone 2 |
| Model formats move | new models need new templates and layers | one architecture family; each model added with a parity test |

## 6. If pure Julia is not enough

The backend interface, tokenizer, templates, parser, constrained output
and scheduler do not depend on who multiplies the matrices. Only
`ops/` and `cache.jl` would be replaced: by llama.cpp through
LlamaCpp.jl (a binary that Julia's package manager installs; no
container), or by MLX through mlx-c. So the pure-Julia attempt costs
little if it has to be abandoned at the gate.

## 7. Decisions needed

1. **Own engine, or build on HuggingFaceTransformers.jl?** Proposed: own
   engine, small and without Flux, using that package and TileInfer.jl
   as references. The alternative is faster to a first token and has
   more models, but puts a one-author, unregistered package and Flux
   under everything.
2. **Backend name.** Proposed `local`, model ids `local/<name>`.
3. **Quantized format.** Quantize in lLLM from safetensors (simplest,
   but downloads the full 16-bit file), or read existing 4-bit files
   (GGUF has the widest choice and small downloads, and a more involved
   format). Decided on 27 December 2026: quantize in lLLM first
   (milestone 4), because the kernel is the risk and this reaches the
   speed test soonest; GGUF and MLX files are milestone 8, the last.
4. **In the `sllm` executable, or only as a Julia package?** Decided in
   milestone 3b: neither. lLLM is its own process, `lllm`, that sLLM
   starts or accepts.
5. **First target models.** Proposed Qwen3 (0.6B to develop, 4B and 8B
   to use). Any model you already have in mind changes milestone 1.
