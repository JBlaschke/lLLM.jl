# lLLM.jl: user guide

How to install lLLM, get a model, and use it: from Julia, through the
`lllm` command, and as the `local` backend of sLLM. The other documents
are for people who change lLLM or write a client for it; the `README.md`
lists them.

## 1. What you need

- An Apple silicon Mac. The GPU code is written for Metal and has only
  been run on Apple silicon (an M4 Max).
- Julia 1.11 or later (developed and tested on 1.13).
- Metal.jl 1.13 or later for the GPU (earlier versions ran the same
  kernels 5 to 11 times slower, so lLLM does not accept them).
- Memory for the model: about the size of its weights file, plus the KV
  caches of the conversations (section 7). Qwen3-0.6B needs about 3 GB,
  Qwen3-4B about 10 GB.

Without Metal.jl everything runs on the CPU, in a reference
implementation that is written to be checked against, not to be fast:
about 20 tokens per second on Qwen3-0.6B. It is useful for trying things
out and for tests.

## 2. Installing

### As a package

lLLM is not in the General registry. Add it by its address, and Metal.jl
beside it:

```julia
using Pkg
Pkg.add(url = "https://github.com/JBlaschke/lLLM.jl")
Pkg.add("Metal")
```

Metal.jl is a weak dependency: lLLM's GPU code is loaded when both
packages are (`using Metal, lLLM`, in either order).

### The `lllm` command, from a checkout

```sh
git clone https://github.com/JBlaschke/lLLM.jl
cd lLLM.jl
julia --project=app -e 'using Pkg; Pkg.instantiate()'
bin/lllm --version
```

`bin/lllm` is a shell script that runs Julia with the environment `app/`
of the checkout. Put it on your `PATH` by adding the `bin` directory, or
by a symbolic link (the script follows links back to the checkout):

```sh
ln -s "$PWD/bin/lllm" ~/.local/bin/lllm
```

Two environment variables change how `bin/lllm` starts:

| Variable | Default | Meaning |
|---|---|---|
| `LLLM_THREADS` | `2` | Julia threads for the work. One more, interactive, thread is always added: it keeps `status` and `cancel` answered while a model generates. |
| `LLLM_JULIA` | `julia` | The Julia executable to run. |

### The compiled `lllm`

`lllm` can be built as a self-contained directory, with Julia, lLLM and
Metal.jl inside: the same command, for a Mac without Julia, and much
quicker to start (section 7). `docs/app.md` says how to build it, how to
install it from a release, and how a release is made. It takes
`LLLM_THREADS` as well.

## 3. Models

### Where they are

lLLM has no model store of its own. It reads the Hugging Face cache, in
the layout that `hf download` and `transformers` write, and looks for it
in this order:

1. the directory given with `--models-dir` (the command) or `cache = ...`
   (the functions);
2. `$HF_HUB_CACHE`;
3. `$HF_HOME/hub`;
4. `~/.cache/huggingface/hub`.

A model that another program has downloaded there is found, and a model
that lLLM downloads can be used by other programs. A model is named
`org/name`, as on the Hub. Where a name is asked for, a path to a
directory with the model's files is taken as well.

### Getting one

From Julia:

```julia
using lLLM
download_model("Qwen/Qwen3-4B")     # returns the directory
```

Only the files lLLM reads are fetched. A download that was interrupted
goes on where it stopped when the call is repeated, and sizes and
checksums are verified. `$HF_ENDPOINT` names another server, and a token
in `$HF_TOKEN` is sent along.

Or with the Hugging Face command, which fetches the whole repository:

```sh
hf download Qwen/Qwen3-4B
```

### Which ones work

A model is usable when its `config.json` says `"model_type": "qwen3"` and
it comes with `tokenizer.json` and its weights as `model.safetensors`, or
as a complete set of `model-0000X-of-0000Y.safetensors`. `lllm models`
and `list_models()` list exactly the models in the cache that pass this
check.

| Model | Weights | State |
|---|---|---|
| `Qwen/Qwen3-0.6B` | 1.2 GB | Tested. Small and quick; good for trying things out. It makes mistakes a larger model does not (section 4 shows one). |
| `Qwen/Qwen3-4B` | 7.5 GB | Tested, also as the model of a coding agent with tools. |
| `Qwen/Qwen3-1.7B` | | Should work; not run. |
| `Qwen/Qwen3-8B` | 15.3 GB | Tested quantized to 5 bits (5.3 GB, next section). Not run at 16 bits: with its caches it needs more than half the memory of a 36 GB machine. |
| `Qwen/Qwen3-14B` | 27.5 GB | Tested quantized to 5 bits (9.5 GB, next section). Too large at 16 bits for a 36 GB machine. |

The weights are used as published, at 16 bits, unless you quantize them
(next section).

### Quantized models

`lllm quantize` makes a smaller copy of a model, with each weight stored
in 4, 5, 6 or 8 bits instead of 16:

```
lllm quantize Qwen/Qwen3-4B --bits 5
```

The copy goes into the cache as `Qwen/Qwen3-4B-q5` (`-q4`, `-q6`, `-q8`
for the other widths) and is used like any model: by that name in
`lllm serve`, `lllm models` and `load_model`. `--group N` (default 64)
sets how many weights share one scale and offset; `group * bits` must be
a multiple of 32. At 5 bits the 4B takes about 35 seconds and about
2.5 GB of memory of its own; the 16-bit file is read through a mapping,
so a process monitor shows up to 10 GB, most of it pages of that file
that the system can drop. The quantized kernels are for the GPU; the CPU
reads these files too (it is the reference in the tests).

Which width: 5 bits is the default and a fair trade, 6 bits is closer to
the original, 8 bits is nearly the same as 16 and 4 bits loses a lot, most
of all in small models. Measured on 2048 positions of English text (the
0.6B on 2295 positions); "same top" is how often the quantized model
picks the same next token as the 16-bit one, KL is the divergence of its
distribution from the 16-bit one (details in `docs/measurements.md`,
section 10):

| Model | Bits | Same top | Mean KL | File |
|---|---|---|---|---|
| 0.6B | 16 | 100 % | 0 | 1.40 GiB |
| 0.6B | 4 | 70.3 % | 0.348 | 0.31 GiB |
| 0.6B | 5 | 85.4 % | 0.086 | 0.38 GiB |
| 0.6B | 6 | 92.4 % | 0.032 | 0.45 GiB |
| 0.6B | 8 | 98.3 % | 0.0018 | 0.59 GiB |
| 4B | 16 | 100 % | 0 | 7.49 GiB |
| 4B | 4 | 85.3 % | 0.123 | 2.11 GiB |
| 4B | 5 | 92.9 % | 0.030 | 2.58 GiB |
| 4B | 6 | 96.4 % | 0.0081 | 3.04 GiB |
| 4B | 8 | 99.2 % | 0.00055 | 3.98 GiB |

(The 4B rows at 4 and 8 bits were measured before the file layout was
last changed.) The small model suffers most; at 4 bits the 0.6B is of
little use.

Speed on an M4 Max, Qwen3-4B, in tokens per second (best of three runs
on a quiet machine; `docs/measurements.md`, section 10):

| Bits | Answering | Answering after 6000 tokens | Reading a prompt | GPU memory |
|---|---|---|---|---|
| 16 | 37 | 30 | 1190 | 8.1 GiB |
| 4 | 85 | 55 | 1110 | 2.8 GiB |
| 5 | 82 | 53 | 1110 | 3.2 GiB |
| 6 | 73 | 50 | 1100 | 3.7 GiB |
| 8 | 60 | 43 | 1080 | 4.6 GiB |

A quantized model answers about twice as fast as the 16-bit one, because
answering is bound by how fast the weights can be read. It reads a prompt
a little slower, at 90 to 93 % of the 16-bit rate: for a prompt the
weights are expanded first. The memory is with the cache of a 2000-token conversation.

The larger models at 5 bits, on the same machine:

| Model | File | Answering | Answering after 6000 tokens | Reading a prompt | GPU memory |
|---|---|---|---|---|---|
| `Qwen/Qwen3-8B` | 5.3 GiB | 51 | 38 | 630 | 5.9 GiB |
| `Qwen/Qwen3-14B` | 9.5 GiB | 31 | 21 | 340 | 10.3 GiB |

Quantizing reads the 16-bit files from the disk, so they must be
downloaded first (15 and 28 GB); it takes one and a half and two and a
half minutes and about 7 GB of memory.

## 4. From Julia

### One question

```julia
using Metal, lLLM        # without Metal: device = :cpu below

dir   = model_dir("Qwen/Qwen3-0.6B")     # nothing when it is not in the cache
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

It prints `The capital of France is **Paris**.` piece by piece. What the
parts are:

- `load_model` maps the weights file; nothing is read until the first
  token needs it, so the load is quick and the first answer is slower
  than the later ones (the GPU kernels are also compiled then).
- A `Context` is a model with the KV cache of one conversation.
  `Context(model; capacity = 4096)` sets how many tokens it has room for
  at first.
- `render_prompt` writes the conversation as the model's chat template
  does. `model.config.family` is the family to pass (`:qwen3`).
  `thinking = false` asks the model to answer without reasoning first.
- `encode` gives token ids, 0-based as in the model files.
- `generate` runs the prompt and samples the answer. `sampling =
  model.config.sampling` takes the settings the model's authors
  recommend; the default is greedy. Other options: `rng` (for a
  repeatable answer, `Random.Xoshiro(seed)`), `stop` (strings that end
  the answer), `should_stop` (a function that is asked before each
  token).
- `result` has the `text`, the `tokens`, why it ended (`finish`: `:stop`,
  `:length`, `:stop_sequence` or `:interrupted`), `prompt_tokens`,
  `cached_tokens`, and the seconds spent on the prompt and on the answer.

The docstring of each exported name says more (`?generate` in the REPL).

### A conversation, reasoning and tools

The text of a Qwen3 model holds its reasoning between `<think>` tags and
its tool calls between `<tool_call>` tags. `StreamParser` turns the
pieces of text into events: `TextEvent`, `ReasoningEvent` and
`ToolCallEvent`. The conversation is a vector of `ChatMessage` that you
keep and render again for every turn; `generate` finds what the context
already holds and runs only the rest.

```julia
using Metal, lLLM, JSON

dir    = model_dir("Qwen/Qwen3-4B")
model  = load_model(dir; device = :metal)
tok    = load_tokenizer(dir)
ctx    = Context(model)
family = model.config.family

weather = Tool(
    "get_weather", "The weather in a city, today.",
    JSON.parse("""{
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
    }""")
)

# One turn of the model: appends its message and returns the result.
function turn!(messages)
    prompt = render_prompt(family, messages, [weather])
    parser = StreamParser(family)
    events = ParseEvent[]
    result = generate(
        ctx, tok, encode(tok, prompt);
        max_tokens = 512, sampling = model.config.sampling,
        on_text = piece -> append!(events, feed!(parser, piece))
    )
    append!(events, finish!(parser))
    text  = join(e.text for e in events if e isa TextEvent)
    think = join(e.text for e in events if e isa ReasoningEvent)
    calls = [e.call for e in events if e isa ToolCallEvent]
    push!(messages, ChatMessage(
        :assistant, text; reasoning = think, tool_calls = calls
    ))
    return result
end

messages = [ChatMessage(:user, "What is the weather in Paris?")]
turn!(messages)
for call in messages[end].tool_calls
    println(call.name, " ", call.arguments)    # get_weather {"city": "Paris"}
    push!(messages, ChatMessage(
        :tool, "Sunny, 21 degrees."; tool_call_id = call.id
    ))
end
result = turn!(messages)
println(messages[end].content)
```

The second turn answers from the tool's result, for example `The weather
in Paris is sunny with a temperature of 21 degrees.` Its
`result.cached_tokens` shows the reuse: in a run on Qwen3-0.6B, 253 of
the 273 tokens of the second prompt were already in the context.

Things to know:

- The arguments of a tool call are the JSON text the model wrote. Nothing
  forces them to be valid JSON or to follow the schema yet, so check them.
- The schema of a `Tool` should keep its order (`JSON.parse` does; a
  plain `Dict` does not), because it becomes part of the prompt.
- A small model errs in ways a large one seldom does. In six runs of this
  example on Qwen3-0.6B, one ended its turn inside its reasoning and gave
  no answer.
- To watch the answer while it is generated, handle the events inside
  `on_text` instead of collecting them. `bench/chat.jl` in the checkout
  does that, and is a small chat program to copy from:
  `julia --project=bench bench/chat.jl --device metal --chat "Hello"`.

### Memory

GPU memory is not left to Julia's garbage collector. `release!(ctx)`
gives the cache of a context back at once; the context must not be used
after it. Forward passes free their temporaries themselves, so what
stays allocated is the weights and the caches.

## 5. The `lllm` command

```
lllm serve [--connect PATH] [--device auto|metal|cpu] [--memory-gb N]
           [--max-context N] [--models-dir DIR]
lllm models [--json] [--models-dir DIR] [--max-context N]
lllm quantize MODEL [--bits 4|5|6|8] [--group N] [--models-dir DIR]
lllm --version
```

`lllm models` lists the models in the cache, one name per line, and
`lllm --version` prints the version. Neither starts the GPU.

`lllm serve` is the part that does the work. It is not a chat program
and not an HTTP server: it reads requests as JSON lines and writes the
answers as JSON lines, for a client program to talk to
(`docs/protocol.md` is the full description). One `lllm serve` loads
each model once and serves any number of conversations, each with its
own KV cache; one generation runs at a time and the others wait.

| Option | Default | Meaning |
|---|---|---|
| `--device` | `auto` | `auto` takes the GPU when it works and the CPU otherwise; `metal` fails when the GPU does not work; `cpu` never touches it. |
| `--memory-gb` | `8` | The budget for the KV caches of all conversations together. Above it, conversations that are not generating lose their caches, the least recently used first, and run their whole prompt again on their next turn. |
| `--max-context` | the model's own | The most tokens a prompt and its answer may have together. |
| `--models-dir` | the user's cache | A Hugging Face cache directory (section 3). |
| `--connect` | | Connect to a client's Unix socket instead of using standard input and output (section 6). |

Exit code 0 on success, 2 for a wrong command line, 1 for another
failure. Warnings and logs go to standard error.

### Trying it by hand

Start it in a terminal and paste a request, on one line:

```
$ lllm serve
{"event":"ready","protocol":1,"version":"0.1.0","device":"metal","pid":62176}
{"id":"1","op":"generate","model":"Qwen/Qwen3-0.6B","thinking":false,"messages":[{"role":"user","content":"Say hello in French."}]}
{"id":"1","event":"start","prompt_tokens":17}
{"id":"1","event":"text","text":"Bonjour"}
{"id":"1","event":"text","text":"!"}
{"id":"1","event":"text","text":" "}
{"id":"1","event":"text","text":"😊"}
{"id":"1","event":"end","finish":"stop","usage":{"prompt_tokens":17,"cached_tokens":0,"output_tokens":4}}
```

`{"id":"2","op":"status"}` shows what is loaded and how much memory is
in use, `{"id":"3","op":"shutdown"}` or the end of the input (Ctrl-D)
ends it.

## 6. With sLLM

sLLM is a server that puts command-line model programs behind OpenAI and
Anthropic endpoints. Its `local` backend runs models through `lllm`, so
that an editor or an agent which speaks one of those APIs can use a
local model. The backend is on when sLLM's configuration has the table:

```toml
[backends.local]
```

and `lllm` is on the `PATH` of the `sllm` process. The models then
appear as `local/<org>/<name>`, for example `local/Qwen/Qwen3-4B`. The
keys of the table (`device`, `memory_gb`, `max_context`, `models_dir`,
and those below) are described in sLLM's configuration document.

There are two ways the two programs come together:

- **sLLM starts `lllm`** (the default). The first request for a local
  model starts `lllm serve` as a child, and sLLM stops it again when no
  local conversation has been open for five minutes
  (`idle_stop_seconds`), which gives the memory back.
- **You start `lllm`.** `sllm serve` listens on a Unix socket, by default
  `~/.local/state/sllm/local/lllm.sock`, and

  ```sh
  lllm serve --connect ~/.local/state/sllm/local/lllm.sock
  ```

  connects to it. This can be done before or after `sllm` starts, and
  again at any time: the newest `lllm` to connect takes all new
  requests, and the one it replaces is told to stop when its running
  answers are finished. So lLLM can be updated and restarted without
  restarting sLLM. With `autostart = false` in the table, sLLM never
  starts `lllm` itself.

Either way the conversations belong to sLLM and the models, the GPU and
the caches to `lllm`: when `lllm` is restarted nothing is lost, and the
next turn of each conversation runs its whole prompt once.

## 7. What to expect

Measured on an M4 Max with 36 GB that was doing other work as well;
`docs/measurements.md` has every number with how it was taken.

| | Qwen3-0.6B | Qwen3-4B |
|---|---|---|
| Answering, short context | 155 tokens/s | 36 tokens/s |
| Answering, after 6000 tokens of context | 85 tokens/s | 27 tokens/s |
| Reading a prompt of 2000 tokens | 5000 to 6300 tokens/s | 1130 to 1190 tokens/s |
| Reading a prompt of 6000 tokens | 4200 tokens/s | 870 tokens/s |
| GPU memory with one conversation of 6000 tokens | 2.9 GiB | 9.8 GiB |

- **The first request is slower.** A new `lllm serve` is ready in about
  3 s; its first request also reads the weights from disk and compiles
  the GPU kernels. A coding agent's first request (about 6200 tokens of
  system prompt and tools) took 21 to 23 s on Qwen3-4B with the model
  loaded, and about 32 s when `lllm` had to be started for it. Later
  turns of the same conversation run only what is new: 4.5 to 6 s.
- **The compiled `lllm` starts faster.** It is ready in 0.4 s, and has
  the GPU kernels compiled already: the first short answer of a new
  process on Qwen3-0.6B came after 0.9 s, against 6.9 s for `bin/lllm`.
  Once running, the two are equally fast.
- **Memory grows with the conversations.** Each has its own cache; three
  agent conversations of about 5600 tokens on Qwen3-4B came to 15.3 GB on
  the GPU. `--memory-gb` bounds the caches, not the weights.
- **A new conversation reads its whole prompt**, also when it begins like
  an earlier one. Sharing the common beginning is planned.

## 8. Limits

- Qwen3 only, text only.
- 16-bit weights only, so the models that fit are the small ones.
- One generation at a time for each `lllm serve`.
- Tool-call arguments are not forced to be valid JSON, and there is no
  output constrained by a schema.
- macOS on Apple silicon only for the GPU.
- Interrupting `lllm serve` with Ctrl-C ends it, with Julia's signal
  report on standard error. Use `shutdown`, or the end of the input, for
  a clean end.

## 9. When something goes wrong

- **`lllm models` prints nothing.** No usable model is in the cache it
  looked at. Check which cache that is (section 3) and that the model has
  `config.json` with `"model_type": "qwen3"`, `tokenizer.json` and its
  safetensors weights.
- **`lllm` does not start, or sLLM says that `lllm --version` failed.**
  Run `lllm --version` in a terminal: the message says what is missing.
  The usual causes are that `lllm` is not on the `PATH` of the program
  that starts it, or that the environment was not set up (`julia
  --project=app -e 'using Pkg; Pkg.instantiate()'` in the checkout).
- **The `ready` line says `"device":"cpu"`.** Metal.jl did not load or
  the GPU does not work, and `auto` fell back. `lllm serve --device
  metal` fails instead and prints the reason.
- **It is much slower than the table.** Check that the `ready` line
  says `"device":"metal"`, and look at what else is using the GPU and
  the memory.
- **A request fails with `invalid_request` and a prompt that is too
  long.** The conversation has outgrown the model's context
  (`lllm models --json` shows it) or `--max-context`.
- **The machine runs out of memory.** Lower `--memory-gb` and
  `--max-context`, use a smaller model, and end conversations that are
  over (a client sends `release`; sLLM does).

## 10. Running the tests

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl               # everything offline
julia --project=. test/runtests.jl tokenizer     # files matching a word
```

The offline suite needs no GPU, no model and no network. The others:

| Command | Needs |
|---|---|
| `LLLM_LIVE=1 julia --project=. test/runtests.jl live` | `Qwen/Qwen3-0.6B` in the cache; the `serve` tests also need the `app` environment and the GPU |
| `LLLM_METAL=1 julia --project=bench test/runtests.jl test_metal` | the GPU (`julia --project=bench -e 'using Pkg; Pkg.instantiate()'` first) |
| `LLLM_LIVE=1 LLLM_METAL=1 julia --project=bench test/runtests.jl live_metal` | the GPU and `Qwen/Qwen3-0.6B` |

`AGENTS.md` has the rules for changing the code, and
`docs/architecture.md` the contracts between its files.
