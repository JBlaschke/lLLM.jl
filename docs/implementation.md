# lLLM.jl: work units

How the plan (`docs/plan.md`) is cut into pieces that can be written
independently, each by one agent in its own git worktree and branch.
The contracts between the pieces are in `docs/architecture.md`.

## Rules for every unit

- Work only in your worktree, on your branch. Change only the files
  your unit owns, plus your unit's sections of `docs/architecture.md`
  when the contract has to change (say so in your report). Never edit
  `Project.toml`, `src/lLLM.jl`, `test/runtests.jl` or `AGENTS.md`; if
  you need a change there, report it.
- First run `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
- Follow `AGENTS.md` (code style, offline unit suite) and the
  conventions of `docs/architecture.md`, section 1.
- Tests: `test/test_<unit file>.jl` for the offline suite,
  `test/live_<name>.jl` for tests that need the real model. Run yours
  with `julia --project=. test/runtests.jl <substring>` (prefix
  `LLLM_LIVE=1` for the live ones). A unit is done when its acceptance
  list passes and the whole offline suite passes.
- Fixtures come from the Python originals through a script you write as
  `test/fixtures/make_<name>.py` with inline `uv` metadata
  (`# /// script`, pinned versions) and run with `uv run`. Commit the
  script and its output when the output is small (under about 300 kB
  per file); otherwise have the script write to `test/fixtures/debug/`
  (ignored) and keep the committed part small. Python that reads
  downloaded files runs with `-I`-equivalent care: pass paths as
  arguments, do not run it from inside the model directory.
- The model for live tests is Qwen/Qwen3-0.6B, already at
  `~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca/`
  (`config.json`, `generation_config.json`, `tokenizer.json`,
  `tokenizer_config.json`, `model.safetensors`, 1.5 GB, bfloat16).
  Do not download other models: the disk has about 6 GB free.
  (Later units: Qwen/Qwen3-4B is in the cache too, and the disk has
  more room; still do not download without being told to.)
- Scratch files go under
  `/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/T/opencode/`,
  and large ones are deleted when you finish.
- Commit on your branch when done (short imperative subject, a body
  that says what and why). Do not push, merge or touch other branches.
- Report: what you built, the acceptance results with the measured
  numbers, every deviation from the contract, and what you left open.
  Do not report something as working unless you ran it.

## Wave 1 (parallel; no unit needs another)

### Unit `formats`: safetensors, sampling, config, store

Owns `src/safetensors.jl`, `src/sampling.jl`, `src/config.jl`,
`src/store.jl`, their tests. Contract: architecture sections 3 to 6.

Acceptance:

- Round trip: `write_safetensors` then `open_safetensors` gives equal
  arrays for every supported element type and for 0 to 4 dimensions;
  a file written by Python `safetensors` (a small committed fixture,
  including a bfloat16 and a float16 tensor) reads to the values Python
  reports; a file written by lLLM loads in Python (checked once by
  hand in the fixture script, stated in the report).
- `raw_tensor` does not copy (the result shares memory with the map).
- Each malformed-file case of section 3 raises `FormatError`.
- `sample`: greedy and ties; each filter alone against hand-computed
  small cases; the order of filters; `allowed`; reproducible with a
  seeded `rng`; the empirical distribution of 100,000 draws from a
  small case within 1 % of the expected one.
- `load_config` on a committed copy of the Qwen3-0.6B `config.json`
  and `generation_config.json` gives the values of the files; missing
  optional fields default as documented; unsupported `model_type`
  raises.
- `model_dir`, `list_models`, `open_weights` on a fake cache built in a
  temporary directory, including shards; `download_model` against
  `file://` or a local server, including resume/skip and a checksum
  mismatch.
- Live: `open_weights` on the real model lists 311 tensors;
  `tensor(w, "model.norm.weight", Float32)` has 1024 finite values;
  `list_models()` contains `"Qwen/Qwen3-0.6B"`.

### Unit `tokenizer`

Owns `src/tokenizer.jl`, its tests and fixtures. Contract: section 7.

Fixtures (`make_tokenizer_fixtures.py`, using the `tokenizers` and
`transformers` packages): a tiny tokenizer trained on a small corpus
inside the script, with the same normaliser, pre-tokeniser, decoder
and added tokens as Qwen3 (vocabulary around 1000), committed as
`test/fixtures/tiny-tokenizer/tokenizer.json`; and cases
`{text, ids, decoded}` for the tiny tokenizer (offline suite) and for
the real Qwen3 tokenizer (live test). The cases cover: ASCII prose,
code with indentation and tabs, runs of spaces and newlines, leading
and trailing whitespace, contractions, digits, CJK, Arabic, emoji with
modifiers and joiners, combining characters that NFC changes, added
tokens inside text and adjacent to each other, the empty string, and a
long mixed text of at least 20 kB.

Acceptance:

- `encode` equals Python on every case, tiny and real.
- `decode(encode(text))` equals Python's decoding on every case.
- `Detokenizer`: for every case, pushing the ids one at a time and
  flushing gives `decode`; nothing returned by `push!` is invalid
  UTF-8; a multi-byte character split over tokens comes out whole.
- `special = false` treats added tokens as text.
- The speed numbers of section 7, measured and reported.
- Unsupported components raise `FormatError`.

### Unit `chat`: chat types, templates, stream parser

Owns `src/chat.jl`, `src/templates.jl`, `src/parser.jl`, their tests
and fixtures. Contract: sections 8 to 10.

Fixtures (`make_template_fixtures.py`): the real chat template of
Qwen3 (in `tokenizer_config.json` of the model directory) rendered by
`transformers` for at least 30 conversations, committed as JSON
`{name, messages, tools, enable_thinking, add_generation_prompt,
rendered}`. They cover: no system message; system message; several
turns; tools with and without a system message; nested and
non-ASCII tool schemas; an assistant turn with reasoning before and
after the last user message; assistant tool calls (one, several, with
and without text before them; `arguments` given as a JSON string);
tool results (one, several in a row); `enable_thinking` true and
false; `add_generation_prompt` true and false; content with leading
and trailing newlines.

Acceptance:

- `render_prompt` equals `rendered` byte for byte on every fixture.
- Parser: for a set of generated texts (thinking then answer; answer
  only; thinking then two tool calls; text then a tool call; a
  malformed tool call; an unclosed tag at the end; a `<` that starts
  no tag; non-ASCII text), the events are as specified, and equal for
  every way of cutting the text: whole, by character, and 200 random
  cuts with a fixed seed.
- Round trip: for assistant messages built from parser output,
  `render_prompt` of the conversation ends with the text the parser
  was fed (up to the whitespace rule of section 10, which the test
  states exactly).
- No held-back text when it cannot be a tag: after feeding "a < b" the
  text "a < b" has been emitted.

### Unit `probes`: milestone 0 measurements

Owns `bench/probe_q4.jl`, `bench/probe_mmap.jl`, `bench/README.md`,
`docs/measurements.md`. Uses `--project=bench` (Metal.jl 1.13 or
later; check and print the version) and `julia -t 10`.
`bench/feasibility_probe.jl` shows the style and the plain-Julia
kernel that reached 294 GB/s; its numbers are in `docs/plan.md`,
section 1.

1. **4-bit matrix-vector product.** Weights quantized to 4 bits in
   groups along the input dimension, each group with a `Float16` scale
   and offset (`w = scale * code + offset`), group sizes 32 and 64,
   codes packed two to a byte in a layout of your choice, input and
   output `Float16` or `Float32`. Write the kernel in Julia (`@metal`),
   for a matrix of 4096 inputs and 16384 outputs, several matrices in
   a row so that at least 1 GB of packed weights is read per timing.
   Check against a CPU product with the dequantized weights (relative
   error under 1e-3). Report weights per second and packed GB/s, best
   of 10, and what was tried to make it faster (work per thread, loop
   unrolling, reading 32-bit or 64-bit words, where the group sum of
   the input is computed). The gate: 2.0e11 weights per second (25
   tokens per second for an 8B model); 3.3e11 would meet the 40 tok/s
   target of milestone 4. For comparison the `Float16` library product
   does 1.86e11.
2. **Zero-copy weights.** Whether a memory-mapped file can back an
   `MtlArray` without a copy (`unsafe_wrap`, or a Metal buffer made
   with `newBufferWithBytesNoCopy`), what alignment and length that
   needs (16 kB pages), whether one buffer over a whole file can be
   viewed as many arrays at arbitrary offsets, and how the product
   rate and the process memory compare with a copied array. A
   safetensors file cannot pad between tensors, so the answer decides
   the on-disk format of milestone 2.
3. Optional, if time remains: a product that reads bfloat16 weights
   (`UInt16`) and converts in the kernel, against the `Float16` rate.

The result is `docs/measurements.md`: what was run, the numbers, and a
plain verdict on the gate. Report failures as they are; a slow kernel
is a result.

## Wave 2 (after wave 1 is merged)

### Unit `model`: reference operations, cache, model, parity

Owns `src/ops/reference.jl`, `src/cache.jl`, `src/model.jl`, tests,
fixtures. Contract: sections 11 to 13. Needs `formats`.

Fixtures (`make_model_fixtures.py`, `torch` and `transformers` on the
CPU in float32): a tiny random Qwen3 model (2 layers, hidden 64, 4
heads, 2 key heads, head dimension 24 so that `heads * head_dim`
differs from `hidden`, vocabulary 256) saved as safetensors with its
`config.json` under `test/fixtures/tiny-qwen3/`, with logits for a few
token sequences; and for the real model, for three prompts, the token
ids, the logits of every position at 1024 fixed vocabulary indices,
and the 20 largest logits of every position with their ids.

Acceptance:

- Each operation against a direct, obviously correct formula on random
  input, and `rope!` and `attention` against values recorded from
  PyTorch.
- Tiny model: all logits within 1e-4 of PyTorch, offline.
- `forward!` in one call, token by token, and in uneven chunks gives
  the same logits (within 1e-4), which tests the cache.
- `truncate!` then continuing equals a fresh run.
- Live: Qwen3-0.6B logits within 1e-3 of `transformers` at the
  recorded indices, and the same 20 largest tokens at every position
  (report the measured largest difference; about 1e-4 is expected).
- Report the CPU speed (tokens per second, prefill and decode).

### Unit `generate`: context, generation, a command to try it

Owns `src/generate.jl`, `bench/chat.jl`, tests. Contract: section 14.
Needs `model`, `tokenizer`, `chat`.

Acceptance:

- With the tiny model and tokenizer, offline: `prefill!` with a
  repeated, extended, and diverging token list runs only what it must
  (counted through `trace` or the cache length) and gives the logits of
  a fresh context; each finish reason; stop strings cut across tokens;
  `on_text` pieces concatenate to `text`; a seeded run repeats.
- Live: greedy generation of 48 tokens for two prompts equals
  `transformers` `generate(do_sample = False)` token for token
  (fixture); a two-turn conversation reports `cached_tokens` equal to
  the first turn's prompt plus its answer.
- `julia --project=. bench/chat.jl "question"` prints an answer from
  Qwen3-0.6B with timings.

## Wave 3 (parallel; milestone 1 is complete and the probes are read)

The two units own different files and do not need each other: the
backend works on the CPU model until the Metal extension is merged.
The shared files were prepared for both: `Project.toml` (weak
dependencies `Metal` and `sLLM`), empty extension modules in `ext/`,
`load_model(dir; device)` with its seam `_load_model(Val(device), dir)`,
and `test/runtests.jl` (files with `metal` in the name run only with
`LLLM_METAL=1`, files with `sllm` only with `LLLM_SLLM=1`).

### Unit `metal`: the model on the GPU (milestone 2)

Owns: `ext/lLLMMetalExt/`, `test/test_metal_*.jl`,
`test/live_metal_*.jl`, `bench/decode.jl`, `bench/chat.jl` (a
`--device` option), section 15 of `docs/architecture.md`, a section of
`docs/measurements.md`. It may make the smallest changes that GPU arrays
need in `src/ops/reference.jl`, `src/cache.jl`, `src/model.jl` and
`src/generate.jl` (for example where a signature names `Array`, where
the cache takes its element type from the embedding, where logits go to
`sample`), with sections 11 to 14 kept true and every existing test
passing.

Runs in the `bench` environment (Metal.jl 1.13):
`LLLM_METAL=1 julia --project=bench test/runtests.jl metal`.

Acceptance:

- each operation on the GPU against the reference operation on random
  input, including `attention` with a cache longer than the queries and
  `rope!` at a non-zero position;
- tiny model: logits of the GPU model within 1e-3 of the reference
  model with the same weights (rounded to 16 bits if the GPU holds them
  so), for one call, token by token and uneven chunks; `truncate!` and
  continuing; `reserve!` growth;
- `generate` on the GPU model: the offline generation tests that do not
  depend on the device pass with it (greedy tokens equal the CPU's on
  the tiny model; stop strings; a seeded sampled run repeats);
- live, Qwen3-0.6B: logits within 2e-2 of the recorded `transformers`
  values with the same 5 largest tokens at every position where the
  recorded gap between neighbours exceeds the tolerance; greedy
  generation equals the 48 recorded tokens for both prompts (if a token
  differs, show the two logits at that position: a near tie is
  acceptable and is reported, anything else is a bug);
- speed, Qwen3-0.6B, measured through `generate` (greedy, 256 tokens
  after a prompt of about 200) with `bench/decode.jl`: **decode at 100
  tokens per second or more**; prefill tokens per second for a prompt
  of 2000 tokens; load time; memory of the process. Each number with
  the load of the machine at the time (`uptime`), because other work
  runs on it;
- Qwen3-4B (in the cache if the download has finished: check
  `model_dir("Qwen/Qwen3-4B")`; do not download it yourself): loads,
  answers a question sensibly through `bench/chat.jl --device metal`,
  **decodes at 23 tokens per second or more**; report prefill and
  memory. If the model is not there, say so and stop at 0.6B;
- a table in `docs/measurements.md` of where the time of one decode
  step goes (products, normalisations, attention, the copy of the
  logits, sampling), and what was tried.

### Unit `backend`: the sLLM provider (milestone 3)

Removed after milestone 3b (wave 5): the extension, its tests and
`test/env_sllm/` are gone, as are the weak dependency `sLLM` and the
`LLLM_SLLM` switch of `test/runtests.jl`. What follows is the record of
the unit as it was given.

Owns: `ext/lLLMsLLMExt/`, `test/test_sllm_*.jl`, `test/live_sllm_*.jl`,
`test/env_sllm/setup.jl`, section 16 of `docs/architecture.md`, and the
changes in sLLM, which are made in a worktree of that repository on a
branch of its own (never in the user's checkout, never pushed).

`test/env_sllm/setup.jl <path to sLLM.jl> [--metal]` makes the
environment `test/env_sllm` (its `Project.toml` is not committed) with
lLLM and sLLM as development packages, and Metal on request. Tests:
`LLLM_SLLM=1 julia --project=test/env_sllm test/runtests.jl sllm`.

Changes in sLLM (each with tests and its `docs/architecture.md`):

1. a backend without a command line program does not need `command`;
2. `TurnOptions` gains `temperature`, `top_p` and `seed`, read from the
   requests of the APIs that have them; the existing backends go on
   ignoring them;
3. a documented way to register a backend from outside
   (`register_backend!` or the `BACKEND_CONSTRUCTORS` dictionary).

Acceptance:

- offline (tiny model, tiny tokenizer, CPU): the session rules of
  sLLM's architecture sections 4 and 5 hold: event order; text,
  reasoning and tool-call events from a scripted model; `:tool_use`
  then `send!` with tool results; statuses; `interrupt!` during a
  stream; `close` during a stream; `send!` in a wrong status; history
  seeding; `stop`, `max_output_tokens`; exact `Usage` with
  `cache_read_tokens` on the second turn; a prompt longer than
  `max_context`; an unknown model; the memory budget drops the context
  of an idle session and the session still answers; two sessions used
  alternately from two tasks do not corrupt each other;
- sLLM's own mock conformance tests, where they apply to any backend,
  run against `LocalBackend`;
- through sLLM's `Engine` and its HTTP server with a configuration file
  that has `[backends.local]`: an OpenAI chat completion, streamed and
  not, and an Anthropic message, answered by the tiny model;
- live (Qwen3-0.6B, CPU): `sllm ask`-equivalent through the engine
  answers a question; a request with one tool gets a tool call with
  valid JSON arguments, and the following request with the tool result
  gets an answer that uses it; `cache_read_tokens` is reported;
- sLLM's whole unit suite passes with the changes.

## Wave 4 (one unit; milestones 2 and 3 are complete)

### Unit `longctx`: GPU memory and long contexts

Read `docs/measurements.md`, sections 5 and 6, first. An agent's first
request is about 6000 tokens, and there the GPU model has two faults.

Owns: `ext/lLLMMetalExt/`, `test/test_metal_*.jl`,
`test/live_metal_*.jl`, `bench/decode.jl`, a new `bench/longctx.jl`, a
new section 7 of `docs/measurements.md`, sections 11 to 15 of
`docs/architecture.md`. May change `src/model.jl`, `src/cache.jl`,
`src/generate.jl` and `src/ops/reference.jl` as little as the work
needs, with the CPU results unchanged. Not `ext/lLLMsLLMExt/`.

Part 1, memory (must). A forward pass leaves every temporary GPU array
to Julia's collector, which does not see their size: 3.7 GB after one
1501-token prompt on the 0.6B, and by the array sizes about 4.6 GB for
each 512-token chunk on the 4B. They are to be freed when the pass no
longer needs them (`_free!`, see section 12 of the architecture; a
view or reshape of a GPU array holds the memory too), or not allocated
at all.

Part 2, speed with a long context. On the 4B, prefill falls from 557
tok/s at 2000 tokens to 241 at 6000, and decode from 33 tok/s to 19.5.
Find where the time goes and reduce it. Candidates, to be measured and
not assumed: a prefill attention that shares the keys between queries
(matrix products instead of one pass over the keys for each query); a
16-bit KV cache read as `Float32` (half the traffic of a decode step
and half the memory of a session), if the results stay within the
tolerances below.

Safety: the machine is shared and restarted once during a long-prompt
run on the 4B. Develop on the 0.6B. Print
`Metal.device().currentAllocatedSize` beside what you measure. Run the
4B only when part 1 is done, one process at a time, and stop if the
allocated size passes 16 GB.

Acceptance:

- memory, 0.6B, measured with the collector disabled around the calls:
  a `prefill!` of 2000 tokens followed by 64 generated tokens leaves the
  allocated size within 50 MB of what the context's cache and the
  weights account for; the peak during it is within 400 MB of that;
- a test in `test/test_metal_model.jl` that fails if the temporaries of
  `forward!` are left behind again;
- the offline suite, the metal tests and the live metal tests pass, the
  live logits still within the tolerance of `live_metal_model.jl` and
  greedy generation still equal to the recorded tokens;
- speed, quiet machine, `uptime` beside every number, before and after
  in one table: 0.6B decode and 2000-token prefill not slower than
  section 5 (135 tok/s, 1800 tok/s); 4B prefill of 6000 tokens at 400
  tok/s or better; 4B decode after 6000 tokens at 26 tok/s or better.
  If a target is not reached, say what limits it, with numbers.

## Wave 5 (milestone 3b: lLLM as a process)

Two units work at the same time, one in lLLM and one in sLLM, on the two
sides of `docs/protocol.md`. That document is the contract between them:
neither unit changes it. Where it is unclear, take the reading closest
to its text and say so in the report.

### Unit `serve`: the `lllm` command and its server

Read `docs/protocol.md` first, then `ext/lLLMsLLMExt/` (`backend.jl`,
`session.jl`): the extension is the in-process backend this unit
replaces, and its logic for loading models, the memory budget, cache
reuse, stopping and mapping the parser's events is to be carried over,
without the sLLM types.

Owns: `src/serve.jl` (already included by `src/lLLM.jl`; split it into
`src/serve/*.jl` included from it if it grows), `app/lllm.jl`,
`bin/lllm`, `test/test_serve*.jl`, `test/live_serve*.jl`, helpers under
`test/` for them, a new `bench/serve.jl`, a new section 17 of
`docs/architecture.md`, a new section 8 of `docs/measurements.md`. May
change other files of `src/` as little as the work needs (for example a
cache directory argument for `list_models`, which the extension works
around with the private `_usable`), with their architecture sections.
Not `ext/`, not `test/test_sllm_*`, not `test/env_sllm/`, not
`app/Project.toml`, not `docs/protocol.md`.

What to build:

- `lLLM.serve(input::IO, output::IO; device, memory_gb, max_context,
  models_dir, loader)`: the protocol on two streams, so that the offline
  tests drive it in the test process through pipes, with stand-in models
  (`loader`, as in the extension; `test/env_sllm/helpers.jl` has the
  stand-ins `Scripted` and `Folded`, to be copied without their sLLM
  parts). It returns when the input ends or after `shutdown`.
- `lLLM.main(args) -> Int`: the command line of section 7 of the
  protocol, returning the exit code.
- `app/lllm.jl` and `bin/lllm`: the executable. `bin/lllm` is a shell
  script that finds the repository from its own path (it may be reached
  through a symbolic link) and runs Julia with the environment `app/`,
  which has lLLM and Metal.jl. `serve` loads Metal.jl unless
  `--device cpu`; `models` and `--version` must not load it. The number
  of threads comes from `LLLM_THREADS` when set; choose the default by
  measuring, and say what you measured.
- Standard output belongs to the protocol. Julia, Metal.jl and the
  compiler print warnings; none of it may reach the protocol stream.
  Keep the original descriptor for the protocol and point `stdout` at
  standard error before anything else is loaded.
- Threads: one task reads requests and answers `models`, `status`,
  `cancel` and `release` without waiting for a generation; each
  `generate` runs in its own task; one generation at a time has the GPU,
  the others wait in the order they arrived and can be cancelled while
  they wait. Writes to the output are whole lines under one lock.
  Rendering, tokenizing and parsing of a waiting request may run beside
  the generation that holds the GPU if that is simple to do safely.
  Several generations at once on the GPU (batching) and one worker
  process for each model are later work: do not build them, and do not
  build anything that would have to be undone for them.

Safety as in unit `longctx`: develop on Qwen3-0.6B, one GPU process at a
time, print the allocated GPU memory beside measurements, stop above 16
GB. `pgrep -fl julia` before you finish: no child of yours is left.

Acceptance:

- offline (`test/test_serve*.jl`, no GPU, a few seconds): every request
  of the protocol with its answers, on stand-in models; the stream of a
  text turn, a reasoning turn and a tool-call turn; `cached_tokens` on
  the second turn of a session and 0 after `release`; the memory budget
  takes the least recently used cache; a second `generate` for a busy
  session, an unknown model, a prompt longer than the context, each
  option out of range, an unknown `op`, a line that is not JSON: each is
  the `error` the protocol names, and the server goes on; two requests
  wait in order; `cancel` of a running and of a waiting request;
  `models` and `status` answered during a generation; `shutdown` and the
  end of the input both end `serve`, with running streams ended as
  `interrupted`; every line written parses as one JSON object;
- live (`test/live_serve*.jl`, `LLLM_LIVE=1`, starts `bin/lllm serve` as
  a child; skipped with a message when `app/` is not instantiated):
  `ready` arrives; greedy generation on Qwen3-0.6B gives the same text
  as `generate` in the test process does on the CPU for the same
  prompt, or, if GPU and CPU differ there, the recorded tokens of
  `live_metal_generate.jl`; a tool-call turn and its continuation with
  `cached_tokens > 0`; `cancel` ends a long generation within a second;
  after `release` of every session `gpu_bytes` is within 50 MB of its
  value after the model was loaded; nothing but protocol lines on
  standard output; after the end of the input the child exits 0 within
  5 s;
- `lllm --version` and `lllm models --json` work without loading
  Metal.jl; their times are in the report;
- speed (`bench/serve.jl`, through the child, `uptime` beside every
  number): decode on the 0.6B and the 4B within 5 % of `bench/decode.jl`
  run in the same minute; the time from starting the child to `ready`,
  and from a first `generate` to its first piece on the 4B (the model
  load is in it), measured and written down, with what they consist of;
- the offline suite passes (12780 pass and 3 broken before this unit,
  plus the new tests), in well under a minute; the metal tests still
  pass.

Added while the unit was running (the user's request): section 9 of the
protocol, `lllm serve --connect PATH`. `Sockets` (standard library) is
now a dependency of lLLM and loaded in `src/lLLM.jl`. In addition to the
above:

- the state that outlives a connection (the loaded models, the options)
  is apart from the state of one connection (requests, sessions and
  their caches), so that `serve` on two streams and the connecting form
  share everything but the loop around them;
- offline tests, with the test process listening on a socket in a
  temporary directory (keep the path short: a socket path has at most
  about 100 bytes) and stand-in models: `ready` after connecting; a
  turn; the test closes the connection, a running stream is stopped,
  `lllm` connects again, writes `ready` again, the loader was called
  once only and the session's cache is gone (`cached_tokens` 0);
  started before anybody listens, it connects when the listener
  appears; `shutdown` ends it; `--connect` on the command line reaches
  it;
- live: `bin/lllm serve --connect` connects to the test's listener and
  answers a turn on Qwen3-0.6B; after the test closes the connection and
  accepts the next, a turn starts without loading the model again (its
  time to the first piece is in the report); the process ends on
  `shutdown` with exit code 0, and on SIGTERM.


## Wave 6 (milestone 7: a compiled `lllm`)

### Unit `app`: `lllm` built with PackageCompiler, and its workflows

Read `docs/measurements.md`, section 4 (Metal.jl in a compiled
application: what works, what a missed kernel costs), `bench/app_probe/`
(the build that section describes), `app/lllm.jl`, `bin/lllm`,
`src/serve/main.jl`, and section 7 of `docs/protocol.md` first. The
command line and the protocol do not change: the compiled `lllm` is the
same command, started faster and usable on a Mac without Julia.

Owns: `app/` (all of it, `app/Project.toml` included: it becomes a
package with the dependencies it has now, lLLM and Metal, and no
others), `.github/workflows/`, a new `docs/app.md`, a new section 18 of
`docs/architecture.md`, a new section 9 of `docs/measurements.md`, the
entry for milestone 7 in `docs/plan.md`, and `.gitignore`. May change
`bin/lllm`, `test/live_serve*.jl` and `test/serve_helpers.jl` as little
as the work needs. PackageCompiler is a dependency of the build
environment only (`app/builder/Project.toml`), never of lLLM or of the
app package. No other new dependency, Comonicon included: the command
line is `lLLM.main`.

Layout (rename if something forces it, and say so):

```
app/
    Project.toml         package lLLMApp: lLLM (path ".."), Metal
    src/lLLMApp.jl       julia_main()::Cint
    lllm.jl              as now: what bin/lllm runs from a checkout
    precompile_app.jl    the precompile run
    build.jl             the build
    builder/Project.toml PackageCompiler
    launcher.sh          becomes bin/lllm of the bundle
    smoke.jl             checks a built bundle
    build/               output, ignored by git
```

What to build:

- `julia --project=app/builder app/build.jl [<output dir>]` writes the
  relocatable bundle `<output dir>/lllm` (default `app/build/lllm`) with
  `PackageCompiler.create_app` (`incremental = false`, `filter_stdlibs =
  true`, as the probe). It prints the size and what the precompile run
  covered.
- `lLLMApp.julia_main` does what `app/lllm.jl` does, with Metal.jl in
  the image. Standard output still belongs to the protocol of `serve`:
  claim it first, and check that nothing which Metal.jl or the runtime
  prints while the image loads reaches it. `--device auto` on a machine
  where `Metal.functional()` is false uses the CPU after a warning,
  `metal` exits 1, `cpu` never touches the GPU.
- Threads. `serve` needs its interactive thread (`bin/lllm` runs `-t
  2,1`), and a PackageCompiler application starts with one thread
  unless `JULIA_NUM_THREADS` says otherwise. The bundle's `bin/lllm` is
  therefore a small shell script (`app/launcher.sh`) beside the real
  executable: it follows symbolic links as `bin/lllm` of the checkout
  does, sets `JULIA_NUM_THREADS` to `${LLLM_THREADS:-2},1` and `exec`s
  the executable. Check with `status` during a generation that the
  threads are there. If you find a way to give the executable its
  default without a script and without a second start, take it and say
  so.
- The precompile run (`app/precompile_app.jl`) needs no downloaded model
  and no network: a build on a GitHub runner has neither. It drives
  `lLLM.main` as a client would (`--version`, `models --json`, and a
  `serve` conversation through pipes with a text turn, a reasoning turn,
  a tool call and its continuation, `status`, `cancel`, `release`,
  `shutdown`) on a model it makes or takes from `test/fixtures/` (the
  bundle does not contain it; say in `docs/app.md` what the build reads).
  On the CPU always. On the GPU when `Metal.functional()` and the
  kernels run; a GPU that is absent or fails (a runner's paravirtual
  device may) must not fail the build: catch, say so in the build
  output, go on with the CPU part. The kernels are specialised on the
  model's shapes (`Val` parameters: head dimension, heads per key-value
  head, and others; read `ext/lLLMMetalExt/`), so the fixture model's
  kernels are not Qwen3's. Find out which kernel specialisations
  Qwen3-0.6B and Qwen3-4B use for prefill and decode, short and long
  context (the split attention starts at 1024 tokens), and have the
  precompile run compile those, with a model made for the purpose
  (random weights, real shapes where the types depend on them, few
  layers, small). Measure what that gains (below); if it gains nothing
  measurable, leave it out and say so.
- Nothing of the build machine's models may get into the bundle: no
  model is loaded at module load time or kept in a global. Check the
  bundle's size against the probe's (about 1 GB) and look for a
  `safetensors` header or the fixture's tensor names in `sys.dylib`.
- `julia --project=. app/smoke.jl <path to bundle>/bin/lllm` checks a
  bundle without a GPU and without a downloaded model: `--version`,
  `models --json` on an empty directory, a wrong command line (exit code
  2), and a `serve --device cpu` conversation on a fixture model given
  as a directory path, every line of standard output one JSON object,
  exit code 0 after `shutdown`. It runs from a directory other than the
  repository and with `HOME` and `JULIA_DEPOT_PATH` pointing at empty
  directories, and it checks that they are still empty.
- `test/live_serve.jl` and `test/live_serve_connect.jl` take the command
  from `LLLM_BIN` when set (default `bin/lllm` of the checkout), so that
  the same tests run against a bundle.
- `.github/workflows/ci.yml`: the offline suite on Linux and macOS, on
  Julia 1.11 and on the current release, for pushes to `main` and pull
  requests.
- `.github/workflows/release.yml`: on a tag `v*` and by hand
  (`workflow_dispatch`). One job on an Apple silicon runner (the label
  from the repository variable `LLLM_RELEASE_RUNNER`, default
  `macos-latest`): Julia 1.13, instantiate, build, `app/smoke.jl`,
  `lllm-macos-aarch64.tar.gz` with a `.sha256` file, uploaded as a
  workflow artifact, and attached to the GitHub release when the run is
  for a tag. The tag must equal `v` plus the version in `Project.toml`;
  fail early if not. Follow `sllm-release.yml` of sLLM (in the
  `.github/workflows/` of its repository, read only) for the actions
  and their versions. lLLM has no remote yet, so the workflows
  cannot be run: check their syntax (`actionlint` if it is installed,
  else parse the YAML), run each `run:` step's commands by hand in the
  worktree where that is possible, and write at the top of each file
  what was and was not checked, as that file does. Say in the file what
  is known about memory (the standard macOS runner has 7 GB; measure
  what this build needs) and about the runner's GPU (paravirtual; the
  build must pass without it).
- `docs/app.md`, for a user: build from source; install from a release
  (unpack, link `lllm/bin/lllm` into the `PATH`, the quarantine
  attribute of a downloaded archive and how to remove it, no Julia
  needed); where models are looked for; `LLLM_THREADS`; use with sLLM
  (`command` in `[backends.local]`); how a release is made (version in
  `Project.toml`, tag, what the workflow does); what is not done
  (signing with a Developer ID and notarisation, other platforms).

Not in this unit: a command to download a model, code signing with a
Developer ID, a Linux or Intel build, changes to the protocol, to `src/`
(report what you would need) or to sLLM.

Safety: the user's `sllm serve` on port 8484 and the `lllm` it started
are in use, also by you (you run through that server): never stop,
signal or restart them, and do not write to `~/.local/bin`,
`~/.config/sllm` or `~/.local/state/sllm`. One build at a time (a build
needs about 10 GB of memory; look at `memory_pressure` first). GPU work
on Qwen3-0.6B; one run on the 4B for the measurement, only when
`pgrep -fl "lllm"` shows no other `lllm` with a model loaded, and stop
above 16 GB of GPU memory. `pgrep -fl "lllm|julia"` before you finish:
no process of yours is left. Builds go to `app/build/` or to the scratch
directory, and builds you do not need any more are deleted (1 GB each).

Acceptance:

- the bundle builds from a clean worktree with the two commands of
  `docs/app.md`; build time, peak resident memory (`/usr/bin/time -l`)
  and size are in the measurements;
- `app/smoke.jl` passes on it, also after the bundle is moved, and
  through a symbolic link to `bin/lllm`;
- `LLLM_BIN=<bundle>/bin/lllm LLLM_LIVE=1 julia --project=. test/runtests.jl live_serve`
  passes (the GPU, Qwen3-0.6B), as it does for `bin/lllm`;
- started by a compiled Julia application's environment (the test of
  `live_serve.jl` for it), the bundle works;
- measured, bundle against `bin/lllm` of the checkout, same machine and
  minutes, `uptime` beside: `--version` and `models --json` wall time;
  `serve` to `ready`; a first `generate` on Qwen3-0.6B to its first
  piece and to its end, short prompt and a prompt above 1024 tokens;
  the same on the 4B once; decode rate after that (it must be the
  same); and the first `generate` with and without the kernels in the
  precompile run, if you built both;
- the offline suite passes (13101 pass and 3 broken before this unit),
  in well under a minute; `test_metal` and `live_metal` still pass.

## Wave 7 (milestone 4: quantized weights)

### Unit `quant`: 4, 5, 6 and 8-bit weights, quantized by lLLM

Decision 3 of the plan is taken: lLLM quantizes a model from its
safetensors files and stores the result as a model of its own; reading
GGUF and MLX files is milestone 8 and not part of this unit. Read
`docs/measurements.md`, sections 1 (the 4-bit kernel and its layout), 2
(mapped files), 5 and 7 (where a decode step and a prefill go), and
`bench/probe_q4.jl`, and sections 3, 6, 11, 13, 15 and 17 of
`docs/architecture.md` first.

Owns: a new `src/quantize.jl`, `test/test_quantize.jl`,
`test/test_metal_quant*.jl`, `test/live_quant*.jl`,
`test/live_metal_quant*.jl`, a new `bench/quant.jl`, a new section 20
of `docs/architecture.md`, a new section 10 of `docs/measurements.md`,
a section on quantized models in `docs/guide.md`. May change, as little
as the work needs and with the results for models that are not
quantized unchanged: `src/safetensors.jl` (new element types),
`src/store.jl`, `src/model.jl`, `src/ops/reference.jl`,
`src/serve/main.jl` (the new command), `ext/lLLMMetalExt/`,
`app/precompile_app.jl`, `app/fixture.jl`, `app/smoke.jl`,
`docs/site/api.md`, `bench/README.md`, and the sections of
`docs/architecture.md` of the files changed. For this unit the rule
about `src/lLLM.jl` is lifted for one line, the `include` of
`quantize.jl`. No new dependency.

The first version of this unit had 4 and 8 bits only; the 4-bit models
changed the most likely token at 14.75 per cent of the positions on the
4B, so the unit was widened to 5 and 6 bits (`docs/measurements.md`,
section 10). The scheme (`group` and `bits` are parameters):

- A weight matrix, stored `(in, out)`, is quantized for each output in
  groups of `group` consecutive inputs (default 64). A group has a scale
  and an offset, stored as `Float16`, and each weight a code of `bits`
  bits (4, 5, 6 or 8): `w = scale * code + offset`. That is 4.5, 5.5,
  6.5 or 8.5 bits a weight, with no padding.
- The codes of one output are one continuous stream of bits: the first
  code in the lowest bits of the first 32-bit word, code `k` (0-based) at
  stream bits `bits * k` to `bits * k + bits - 1`, a code that crosses a
  word boundary continuing in the lowest bits of the next word. This is
  how MLX packs its affine mode (groups along the inputs, a scale and a
  bias in the type of the weights), so that milestone 8 can map MLX
  arrays onto ours without repacking. MLX's scales may be negative; ours
  need not be, but nothing may assume a positive scale.
- Every two-dimensional weight is quantized, the embedding (and the
  head, when it is not tied) included. The norm weights stay as they
  are. `bits` may differ between tensors of one file (the keyword
  `classes`); mixes are not the default.
- The default width is one constant (5 at first). `group * bits` must be
  a multiple of 32, so that the codes of a group fill whole words: any
  multiple of 32 for 5 bits, of 16 for 6, of 8 for 4, of 4 for 8;
  otherwise `ArgumentError`. `in` must be a multiple of `group`. Made-up
  models need a group that fits their sizes.
- How a group's scale and offset are chosen is yours: the smallest and
  largest weight (the probe), or a narrower range that lowers the
  squared error. Measure both (below) and keep the better one. The file
  format must not depend on the choice.
- Scale and offset as 8 bits relative to the matrix were considered and
  not taken: at group 64 they save a quarter of a bit and would leave
  MLX's layout (section 10 keeps the rows as a finding).

What to build:

- The file. A quantized model is a model directory like any other
  (`config.json`, `generation_config.json`, the tokenizer files, copied)
  whose weights are one `model.safetensors` with the packed codes, the
  scales and the offsets as tensors, under names derived from the
  original tensor names, and with the format, its version, `bits`,
  `group` and the source (`org/name` and commit) in the file's
  `__metadata__`. Lay the tensors out so that the GPU can use the mapped
  file without a copy (section 15: alignment). Write the layout down in
  section 20 exactly: the next milestone that touches it (8) maps MLX
  files onto the same arrays. A file of a newer version of the format,
  or with tensors missing, raises `FormatError`.
- `quantize_model(source; bits = 5, group = 64, dest = nothing, cache =
  hf_cache_dir(), progress = nothing) -> String`, exported, with a
  docstring. `source` is what `model_dir` accepts. Without `dest` the
  result goes into the same cache, in its layout, as the model
  `<org>/<name>-q<bits>`, with the source's commit as the snapshot
  name; with a source that is a plain directory `dest` is required. It
  works tensor by tensor on the mapped source, so that a 30 GB model can
  be quantized on this machine; the weights file is written under
  another name and renamed when complete, and `refs/main` is written
  last, as `download_model` does. A model that is already quantized
  raises `ArgumentError`.
- `lllm quantize <model> [--bits 4|5|6|8] [--group N] [--models-dir DIR]`: progress on
  standard error, the directory of the result on standard output.
  `lllm models` and `lllm serve` need no change if `list_models` finds
  the result; check that they do.
- The CPU. `load_model(dir; device = :cpu)` of a quantized model gives
  the plain `Model` of section 13 with the weights expanded to
  `Float32`. That is the reference: the reference operations do not
  change, and the GPU is tested against it.
- The GPU. `load_model(dir; device = :metal)` keeps the weights packed.
  `linear` of one column is the kernel of the probe, adapted. The unit
  of work is what packs evenly, `lcm(bits, 32)` bits: 1 word of 8 codes
  (4 bits), 5 words of 32 codes (5), 3 words of 16 (6), 1 word of 4 (8);
  inside a unit every code has a constant position, so a code that
  crosses two words is two shifts and an `or` with constants. How many
  units a lane takes, outputs a simdgroup and simdgroups a threadgroup
  is measured for each width (the sums
  of `x` over the groups are computed once for the matrices that
  multiply the same `x`: `q`, `k`, `v`; `gate`, `up`). `embed` expands
  the columns it needs. For several columns (prefill) there is no
  library product on packed weights: the first thing to try is to
  expand a matrix to `Float16` into a scratch array that is reused, and
  to use the library product on it; measure it, and do better if it
  costs more than the acceptance allows. The scratch memory is freed or
  kept on purpose, and counted (section 13: temporaries). The
  kernel exists for all four widths; the rate of each is stated.
- `app/precompile_app.jl` runs a made-up quantized model too, so that
  the new kernels are in the image of the compiled `lllm`. You need not
  build the bundle; the reviewer does.
- `bench/quant.jl <model> [bits ...]`: quality and speed of a model and
  its quantized forms, and `bench/quant_kernel.jl` for the kernel alone, in the tables of the acceptance below.
- Documents: section 20 of the architecture (the type or types, the file
  layout, the functions, the kernels); the guide (how to quantize, what
  it costs and gains, which form to choose, with your numbers);
  `docs/site/api.md` (a new source file with an exported name needs its
  name in a `Pages` list, or the site does not build: check with
  `julia --project=docs docs/make.jl`).

Safety: as in the units before. The machine is shared. One GPU process
at a time; develop on made-up models and Qwen3-0.6B; Qwen3-4B for the
measurements only, one process at a time, when `pgrep -fl lllm` shows no
`lllm serve` with a model loaded that is not the user's idle one, and
stop above 16 GB of allocated GPU memory. Download nothing. Do not write
into the Hugging Face cache: quantized models go to the scratch
directory (`dest`, or a `cache` there), and you delete them when you
finish (the 4B at 8 bits is 4.3 GB). The user's `sllm serve` and its
`lllm serve` child are in use, also by you: never stop or signal them.
Commit when the CPU side is complete and its tests pass, before the GPU
work, and again at the end.

Acceptance:

- offline (`test/test_quantize.jl`, no GPU): the packing and unpacking
  of codes for all four widths and several group sizes, codes that
  cross words and the last code of a column included; the error of every
  weight within half a scale step plus the rounding of scale and offset
  to `Float16` (for the smallest-and-largest choice; the bound you can
  state for the other); a constant group, a group with one outlier, a
  matrix whose `in` is not a multiple of the group; a made-up model
  quantized with `quantize_model`, found by `list_models` and loaded on
  the CPU, its logits close to those of the source (state how close);
  the errors named above; the `quantize` command on that model;
- on the GPU (`LLLM_METAL=1`, made-up models): the logits of a quantized
  model equal the CPU's on the same directory within the tolerance that
  `test_metal_model.jl` uses for 16-bit weights, for one token and for a
  chunk, at 4, 5, 6 and 8 bits; no temporaries are left behind (the test of
  `test_metal_model.jl`, for a quantized model);
- quality, on Qwen3-0.6B and Qwen3-4B, at 4, 5, 6 and 8 bits, from real
  quantized directories, against the 16-bit model, on the prompts of the
  recorded fixtures of the 0.6B and at least 1000 positions of ordinary
  text in all: the share of positions with the same most likely token,
  the mean and the largest Kullback-Leibler divergence of the
  next-token distribution, the file size, and for the 0.6B the largest
  difference of the logits from the recorded `transformers` values. The
  simulated rows of section 10 are checked against the real 5 and 6 bit
  models of the 0.6B;
- chunk tolerance: a chunk is compared with a CPU model whose expanded
  weights are rounded to `Float16`; section 20 says that prefill uses the
  expanded weights rounded to `Float16` and decode the unrounded ones,
  with the measured difference on the 0.6B (or, if expanding to
  `Float32` costs no speed, that is used and the remark dropped);
- in use: through `lllm serve` with the quantized 0.6B and the quantized
  4B at 5 bits (`--models-dir` in the scratch directory), the tool-call
  turn of `test/live_serve.jl` (or your own, like it): say what came
  back, also when it is not a tool call;
- speed, `bench/quant.jl`, `uptime` beside every number, 16-bit and
  quantized measured in the same minutes, each at least 3 times (best
  and spread; say when the machine was not quiet). One table for the 4B
  with rows 16-bit, 4, 5, 6 and 8 bits: decode with a short context,
  decode after 6000 tokens, prefill of 2000 tokens, file size, allocated
  GPU size after loading. Targets: the 4B at 5 bits decodes at 55 tok/s
  or better with a short context (16-bit: 34 to 36), at 6 bits at 50 or
  better; prefill of 2000 tokens at 5 bits at 80 per cent or more of the
  16-bit rate; the 0.6B at 5 bits not under 120 tok/s (16-bit: 135).
  The rate of the kernel alone on one large matrix for each width, in
  weights and in packed GB a second (`bench/quant_kernel.jl`). If a
  target is not reached, say what limits it, with numbers;
- memory: the allocated GPU size after loading the 4B at 5 bits within
  100 MB of the size of its weights file, and what a prefill adds (the
  scratch array) stated;
- time and peak memory (`/usr/bin/time -l`) of `lllm quantize` on the
  4B at 5 bits, and the size of the result;
- `app/precompile_app.jl` run once by hand as far as it runs without a
  build, its widths including the default;
- the offline suite passes (13101 pass and 3 broken before this unit,
  on Julia 1.13), in well under a minute; `test_metal` and `live_metal`
  still pass with unchanged numbers for 16-bit weights; `live_serve`
  passes; `julia --project=docs docs/make.jl` builds the site.

Not part of the unit: the 8B and 14B models (the milestone's own
numbers). They need downloads; the reviewer measures them after the
merge.

State (end of the work). Met: the format, the CPU side, the kernels at
4, 5, 6 and 8 bits, quality tables on real directories (they match the
simulation), `lllm quantize` time and memory, memory after loading within
100 MB of the file, the tool-call turn through `lllm serve` on the 0.6B
and 4B at 5 bits (by hand), the documents, the offline suite, `test_metal`,
`live_metal`, `live_serve`, the docs build. Open: the speed table
(`bench/quant.jl` is ready, interleaved rounds with spread and load; the
machine was too loaded to take it) and so the speed targets are
unverified; the kernel settings `Q_TUNE` are not tuned; `Float32` against
`Float16` expansion in prefill is not measured; no live test covers a
quantized model through `lllm serve` (the turn was run by hand).

Review. Changed: `linears` on the GPU shared the group sums of the first
matrix with the others whenever the groups agreed, which is wrong for
matrices of different widths (reachable only through `classes`); it now
needs equal widths too, and a test covers it. `lllm quantize` asked for
a `--group` that is a multiple of 8: it refused `--bits 8 --group 4`,
which is valid, and passed `--bits 5 --group 8`, which is not, on to the
library; it now checks that group times bits is a multiple of 32. The
command's default width is `DEFAULT_BITS`.
`test/live_serve_quant.jl` is new, so a quantized model through
`lllm serve` is covered. The low speeds were found to be the closed lid
(`docs/measurements.md`, section 10), not load alone and not the unit.
Still open: the speed table and the choice between 5 and 6 bits as the
default, `Q_TUNE`, the bundle with the quantized kernels, and the 8B and
14B models.

After the merge, with the lid open: the speed table is taken
(`docs/measurements.md`, section 10). The decode targets are met (the 4B
at 5 bits 81.5 tok/s, at 6 bits 73.2; the 0.6B at 5 bits 230); the
prefill target is not (0.70 of the 16-bit rate on the 4B, the target was
0.80). The default width is 5 bits. `Q_TUNE` was tuned: other settings at
6 and 8 bits, worth under 2 %. The 8B at 5 bits decodes at 46 to 51.5
tok/s; the 14B at 5 bits fits (10.3 GiB allocated with a context of 2000
tokens) and decodes at 28 to 31 tok/s, so the milestone is done. Both
answer a tool-call turn through `lllm serve`. The bundle was rebuilt with
`lllm quantize` (167 s; `app/smoke.jl` and `test/live_serve_quant.jl` pass
on it). Still open: prefill.

Prefill, later: the expansion took a third of `linear` on several columns,
because its kernel had a thread for each weight. With a thread for each
group it is 6 to 8 times as fast, and a prompt of 2000 tokens is read at
0.93 of the 16-bit rate on the 4B and 0.97 on the 0.6B, so the target is
met (`bench/quant_prefill.jl`; `docs/measurements.md`, section 10). The
8B reads a prompt at 633 tok/s instead of 455, the 14B at 336 instead of
250. The numbers of the expanded weights are the same.
