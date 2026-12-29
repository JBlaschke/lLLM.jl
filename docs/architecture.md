# lLLM.jl: architecture and contracts

This document fixes what the files of lLLM promise each other, so that
they can be written and changed independently. `docs/plan.md` says why
and in what order; this says what. Code and this document change
together. A section marked *planned* has no code yet.

## 1. Conventions

These hold everywhere. Most bugs in a port of a model come from getting
one of them wrong in one place.

- **Token ids are 0-based**, as in the model files and in Python, and
  are `Int32`. A sequence of tokens is a `Vector{Int32}`. Only array
  indexing adds 1: token `t` is column `t + 1` of the embedding, and the
  largest logit at index `i` is token `i - 1`.
- **Positions are 0-based**: the first token of a context is at
  position 0.
- **A weight matrix is stored as `(in, out)`**: column `j` holds the
  weights of output `j`. A safetensors file stores a PyTorch `Linear`
  weight of shape `[out, in]` in row-major order, and Julia arrays are
  column-major, so the bytes of the file are exactly this array, without
  a copy. A linear layer is therefore `Wt' * x`, written `linear(Wt, x)`.
  The embedding is `(hidden, vocab)`: column `t + 1` is token `t`.
- In general a tensor of shape `[d1, ..., dn]` in a file is a Julia
  array of size `(dn, ..., d1)` over the same bytes.
- **Hidden states are `(hidden, T)`**: one column per position.
  Per-head tensors are `(head_dim, heads, T)`. The projection output of
  length `heads * head_dim` reshapes to `(head_dim, heads)` without
  permuting.
- **The reference implementation computes in `Float32` on `Array`.** It
  is written to be read and checked, not to be fast.
- All of `src/` is one module. Each file exports its own public names
  with an `export` statement at its top; `src/lLLM.jl` only includes.
  Private helpers start with `_`.
- A file that is malformed raises `FormatError` (defined in
  `safetensors.jl`); a wrong argument raises `ArgumentError`.

## 2. Files and layers

```
src/
    lLLM.jl             includes only
    safetensors.jl      safetensors reader and writer         (section 3)
    sampling.jl         SamplingParams, sample                (section 4)
    config.jl           config.json -> ModelConfig            (section 5)
    store.jl            model directories, download, shards   (section 6)
    tokenizer.jl        byte-level BPE, Detokenizer           (section 7)
    chat.jl             ChatMessage, ToolCall, Tool           (section 8)
    templates.jl        chat messages -> prompt text          (section 9)
    parser.jl           generated text -> text, reasoning,
                        tool calls                            (section 10)
    ops/reference.jl    the operations on Array               (section 11)
    cache.jl            KVCache                               (section 12)
    model.jl            Model, load_model, forward!           (section 13)
    generate.jl         Context, prefill!, generate           (section 14)
    serve.jl, serve/    the server behind `lllm serve`        (section 17)
ext/
    lLLMMetalExt/       the operations on MtlArray            (section 15)
app/lllm.jl, bin/lllm   the `lllm` command                    (section 17)
test/
    runtests.jl         runs test_*.jl; live_*.jl with LLLM_LIVE=1
    fixtures/           recorded outputs of the Python originals, and
                        the make_*.py scripts that record them
bench/                  probes and benchmarks; own environment with Metal
```

Dependencies go one way, in the include order of `src/lLLM.jl`. The
files of sections 3 to 10 depend on nothing but `FormatError`, so each
is testable alone. `model.jl` uses the operations only through the
functions of section 11, never by indexing into weights, so that the
Metal extension can supply the same functions for `MtlArray` and
`forward!` runs unchanged.

Metal.jl is a weak dependency: the core package loads and is tested
without it, on any machine. `using Metal, lLLM` loads the extension.

## 3. `safetensors.jl`

The format: 8 bytes little-endian `UInt64` header length `n`, `n` bytes
of JSON, then the tensor bytes. The JSON maps each tensor name to
`{"dtype", "shape", "data_offsets": [begin, end]}` with offsets relative
to the first byte after the header, and may hold `"__metadata__"`, a
map from string to string.

```julia
struct FormatError <: Exception
    msg::String
end

struct TensorInfo
    name::String
    dtype::Symbol          # :F64 :F32 :F16 :BF16 :I64 :I32 :I16 :I8 :U8 :U32 :BOOL
    shape::Vector{Int}     # as in the file (row-major)
    offset::Int            # first byte, from the start of the file
    nbytes::Int
end

struct SafeTensors
    path::String
    tensors::Dict{String, TensorInfo}
    metadata::Dict{String, String}
    data::Vector{UInt8}    # the whole file, memory-mapped read-only
end

open_safetensors(path) -> SafeTensors
Base.keys(st), Base.haskey(st, name), Base.getindex(st, name) -> TensorInfo

raw_tensor(st, name) -> Array      # no copy; size is reverse(shape)
tensor(st, name, Float32) -> Array{Float32}   # converted copy
write_safetensors(path, tensors; metadata = Dict{String, String}())
bf16_to_f32(x::UInt16) -> Float32
```

- `raw_tensor` returns an array over the mapped bytes with the element
  type of the file: `Float32`, `Float16`, `Int64` and so on, and
  `UInt16` for `:BF16` (Julia has no bfloat16 type) and `UInt8` for
  `:BOOL` (a byte other than 0 or 1 is not a valid `Bool`). It does not
  copy when the offset is a multiple of the element size; otherwise it
  copies. The memory is read-only: writing to it crashes. The array
  keeps the mapping alive (through a finalizer), so it may outlive the
  `SafeTensors`.
- `tensor(st, name, Float32)` converts `:F64`, `:F32`, `:F16`, `:BF16`
  to a new `Array{Float32}`. A bfloat16 value is the upper 16 bits of a
  `Float32`, so the conversion is exact.
- `write_safetensors` takes a dictionary (or vector of pairs, order
  kept) from names to arrays of `Float32`, `Float16`, `Int32`, `Int64`,
  `UInt8` (a dictionary is written in sorted order of names). Beware
  that a Julia literal `["a" => x, "b" => y]` converts all arrays to one
  element type; write `Pair{String, Any}[...]` for mixed types. An array of size `(dn, ..., d1)` is written with shape
  `[d1, ..., dn]`, so that reading gives back the same array. The header
  is padded with spaces so that the data starts at a multiple of 8
  (tensors follow each other without gaps, so a tensor after a smaller
  element type may be unaligned).
- Malformed input (short file, header length beyond the file, offsets
  outside the data, size not matching shape and dtype, unknown dtype)
  raises `FormatError` naming the path and the tensor.

## 4. `sampling.jl`

```julia
Base.@kwdef struct SamplingParams
    temperature::Float64 = 0.0     # 0 means greedy
    top_k::Int           = 0       # 0 means off
    top_p::Float64       = 1.0     # 1 means off
    min_p::Float64       = 0.0     # 0 means off
end

sample(logits::AbstractVector{<:Real}, params, rng; allowed = nothing)
    -> Int32                       # a 0-based token id
```

- Greedy takes the largest logit; ties go to the lowest id. The other
  fields are ignored when the temperature is 0. A negative temperature
  or `top_k`, `top_p` outside (0, 1] or `min_p` outside [0, 1] raises
  `ArgumentError`, as does an `allowed` that leaves no token.
- Otherwise, in this order, as in `transformers`: divide by the
  temperature; keep the `top_k` largest; keep the smallest set of the
  most probable tokens whose probability sums to `top_p` or more (ties
  with the smallest kept `top_k` logit are kept, as in `transformers`;
  among equal probabilities the lower id comes first); drop
  tokens whose probability is below `min_p` times the largest; draw
  from what is left, renormalised.
- `allowed`, if given, is a collection of 0-based ids or a `BitVector`
  over the vocabulary; all other tokens are excluded before anything
  else (for constrained output, later).
- The result depends only on the arguments and the state of `rng`. No
  allocation proportional to the vocabulary beyond one work vector is a
  goal, not a contract.

## 5. `config.jl`

```julia
struct ModelConfig
    family::Symbol                 # :qwen3
    vocab_size::Int
    hidden_size::Int
    intermediate_size::Int
    num_layers::Int
    num_heads::Int
    num_kv_heads::Int
    head_dim::Int
    rms_norm_eps::Float32
    rope_theta::Float64
    max_positions::Int
    tie_embeddings::Bool
    bos_token_id::Union{Nothing, Int32}
    eos_token_ids::Vector{Int32}   # every id that ends generation
    sampling::SamplingParams       # the model's recommended defaults
end

load_config(dir) -> ModelConfig
ModelConfig(; kwargs...)           # for tests and tiny models
```

`load_config` reads `config.json` and, if present,
`generation_config.json` (its `eos_token_id`, `temperature`, `top_k`,
`top_p`, `min_p`; absent ones keep the `SamplingParams` defaults). The
family comes from `model_type`; an unsupported one raises
`ArgumentError` listing the supported ones, as does a `rope_scaling`
other than null or the default type (it is not implemented). A missing
`config.json` raises `ArgumentError`; invalid JSON or a missing
`vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers` or
`num_attention_heads` raises `FormatError`. Defaults for the rest
(a null counts as missing): `num_key_value_heads` = `num_heads`,
`head_dim` = `hidden_size ÷ num_heads`, `rms_norm_eps` 1e-6,
`rope_theta` 10000, `max_position_embeddings` 2048,
`tie_word_embeddings` false. The eos ids are those of
`generation_config.json` if it has them, else of `config.json` (an
integer or a list); the bos id is that of `config.json`, else of
`generation_config.json`. `ModelConfig(; kwargs...)` has the same
defaults (and `family = :qwen3`); only `vocab_size`, `hidden_size`,
`intermediate_size`, `num_layers` and `num_heads` are required. Note
that for Qwen3 `num_heads * head_dim` differs from `hidden_size`
(0.6B: 16 * 128 = 2048 against 1024).

## 6. `store.jl`

Models live in the Hugging Face cache, in its layout, so that files
downloaded by other tools are found and nothing is stored twice:
`<cache>/models--<org>--<name>/refs/<revision>` holds a commit hash and
`<cache>/models--<org>--<name>/snapshots/<hash>/` the files.

```julia
hf_cache_dir() -> String
    # $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub
model_dir(name; revision = "main", cache = hf_cache_dir())
    -> Union{String, Nothing}        # a directory path is returned as it
                                     # is; "org/name" is looked up in `cache`
list_models(cache = hf_cache_dir()) -> Vector{String}
    # "org/name" of each usable model
download_model(name; revision = "main", endpoint = ..., progress = nothing)
    -> String                        # the snapshot directory

struct WeightFiles
    files::Vector{SafeTensors}
    index::Dict{String, Int}         # tensor name -> position in files
end
open_weights(dir) -> WeightFiles     # model.safetensors or all shards
Base.keys(w), Base.haskey(w, name), Base.getindex(w, name) -> TensorInfo
raw_tensor(w, name), tensor(w, name, Float32)   # as in section 3
```

- `model_dir` returns an existing directory as it is. Otherwise it reads
  `refs/<revision>` for the commit hash, or takes `revision` itself as a
  hash, and returns the snapshot directory, or `nothing`. Names or
  revisions with `..` raise `ArgumentError`.
- A model is usable when its directory has `config.json` with a
  supported `model_type`, `tokenizer.json`, and `model.safetensors` or a
  complete set of shards `model-XXXXX-of-YYYYY.safetensors` (all
  YYYYY of them). `list_models` checks every snapshot.
- `open_weights` prefers `model.safetensors`. No weights or an
  incomplete set of shards raises `ArgumentError`; a tensor name in two
  shards raises `FormatError`. There is no use of
  `model.safetensors.index.json`: the shards are read.
- `download_model` first asks the Hub for the file list and the commit:
  `GET <endpoint>/api/models/<name>/revision/<revision>?blobs=true`,
  whose reply has `sha` and `siblings` (`rfilename`, `size`,
  `lfs.sha256` for large files). It fetches `config.json`,
  `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`
  (those that exist) and `model.safetensors` or the shards (the
  complete set of the first `-of-YYYYY` found) from
  `<endpoint>/<name>/resolve/<sha>/<file>` (endpoint from
  `$HF_ENDPOINT`, default `https://huggingface.co`; `$HF_TOKEN`, if
  set, is sent as a bearer token) with `Downloads`. Files are real files
  in `snapshots/<sha>/`, not links into a `blobs/` directory, like the
  files of the model already in the cache. A file is written as
  `<file>.incomplete` and renamed after its size and, where known, its
  SHA-256 are checked (`FormatError` on a mismatch; the partial file is
  deleted). A file of the right size is skipped, and an existing
  `.incomplete` file is continued with a `Range` request (a server that
  sends the whole file instead replaces it). `refs/<revision>` is
  written last, so `model_dir` does not find an unfinished download. A
  repository without `config.json`, `tokenizer.json` or complete weights
  raises `FormatError`. `progress(file, bytes_done, bytes_total)` is
  called during a transfer.
- The unit tests exercise it through a private keyword `listing`, a
  function `(endpoint, name, revision) -> (sha, files)` that replaces the
  request to the Hub, against `file://` URLs and a local HTTP server,
  never the network.

## 7. `tokenizer.jl`

Byte-level BPE as written by Hugging Face `tokenizers` in
`tokenizer.json`: normaliser (NFC), pre-tokeniser (a split regex, then
bytes mapped to the 256 printable stand-in characters), merges by rank,
and added tokens that are cut out of the text before anything else.

```julia
load_tokenizer(dir_or_file) -> Tokenizer
encode(tok, text; special = true) -> Vector{Int32}
decode(tok, ids; skip_special = false) -> String
token_id(tok, piece) -> Union{Int32, Nothing}   # an added token, or a vocabulary entry
token_bytes(tok, id) -> Vector{UInt8}
is_special(tok, id) -> Bool
vocab_size(tok) -> Int                          # including added tokens

Detokenizer(tok; skip_special = false)
push!(d::Detokenizer, id) -> String
flush!(d::Detokenizer) -> String
```

- `encode` must give exactly the ids of the Python tokenizer
  (`add_special_tokens = False`) for every case in the fixtures. With
  `special = true`, added tokens that occur in the text become their
  ids (`"<|im_end|>"`, also the non-special ones such as `"<think>"`);
  with `special = false` the text is treated as plain text.
- `decode` concatenates the bytes of the tokens and replaces invalid
  UTF-8 with U+FFFD, as Python does.
- `Detokenizer` is for streaming: `push!` returns the text that became
  complete with this token, and holds back the bytes of an unfinished
  UTF-8 sequence. The concatenation of everything returned, plus
  `flush!`, equals `decode` of all pushed ids.
- Speed: encoding 100 kB of English text takes less than 0.2 s after
  warm-up (an agent's first request is 10,000 to 20,000 tokens), and
  loading the Qwen3 tokenizer less than 2 s.
- Unsupported components in `tokenizer.json` (another model type,
  normaliser, pre-tokeniser, decoder or post-processor, or BPE options
  such as `byte_fallback`, `dropout`, a subword prefix or suffix)
  raise `FormatError` naming them, rather than tokenizing wrongly.
  Supported: normaliser none or NFC; pre-tokeniser `Split` (a `Regex`,
  `Isolated`, not inverted) then `ByteLevel` without prefix space or
  regex; decoder `ByteLevel`; post-processor none or `ByteLevel`.
- `token_id(tok, piece)` takes `piece` as text, not in the stand-in
  alphabet: `" the"`, not `"Ġthe"`; an added token is found by its
  content first. `token_bytes` raises `ArgumentError` for an id that
  does not exist; `decode` and the `Detokenizer` leave such ids out, as
  Python does (a model's vocabulary is larger than the tokenizer's).
- Added tokens follow the `tokenizers` library: those with
  `normalized = false` are cut out of the raw text, the others out of the
  text after normalisation; leftmost match, longest among those at one
  place; `lstrip`, `rstrip` and `single_word` are honoured.
- The split regex is compiled by Julia's `Regex` (PCRE2). It agrees with
  the Python library (Oniguruma) on every code point except those
  classified differently by the two Unicode versions: U+180E and some
  letters added in Unicode 16 (for example U+113C2, U+1609E), which
  Python does not treat as letters. The fixtures keep such cases, and a
  test shows as broken where the two differ: all three on Julia 1.13,
  U+180E alone on Julia 1.11, whose PCRE2 does not know Unicode 16.

## 8. `chat.jl`

lLLM does not depend on sLLM, so it has its own small chat types. A
client sends them as JSON (`docs/protocol.md`, section 4).

```julia
struct ToolCall
    id::String              # "" when the model's format has none
    name::String
    arguments::String       # JSON text of an object
end

struct ChatMessage
    role::Symbol            # :system | :user | :assistant | :tool
    content::String
    reasoning::String       # assistant only; "" if none
    tool_calls::Vector{ToolCall}    # assistant only
    tool_call_id::String    # tool only; "" if none
end
ChatMessage(role, content; reasoning = "", tool_calls = ToolCall[],
    tool_call_id = "")

struct Tool
    name::String
    description::String
    parameters::Any         # JSON Schema, as JSON.parse gives it
end
```

## 9. `templates.jl`

```julia
render_prompt(family::Symbol, messages, tools = Tool[];
    add_generation_prompt = true, thinking = true) -> String
```

The chat template of each model family is written in Julia and must
reproduce the output of the model's own Jinja template byte for byte,
for every case in the fixtures (`thinking` is the template's
`enable_thinking`). JSON inside the prompt (the tool list) is written
the way Python's `json.dumps(x, ensure_ascii = False)` writes it: `", "`
and `": "` as separators, keys in their original order. An unknown
family raises `ArgumentError`.

What the template sees (the fixture script passes exactly this):

- `ChatMessage.role` and `content` are the message's `role` and
  `content`. `reasoning` is `reasoning_content` when it is not empty; an
  empty `reasoning` is the same as no `reasoning_content` key, so the
  template's fallback applies (it splits `</think>` out of the content).
  A message with an explicit empty `reasoning_content` cannot be
  expressed.
- `tool_calls` become `{"type": "function", "function": {"name",
  "arguments"}}` with `arguments` the JSON *string*, which the template
  inserts as it is. `ToolCall.id` and `tool_call_id` are not used.
- A `Tool` becomes `{"type": "function", "function": {"name",
  "description", "parameters"}}`; all three keys are always written,
  also when the description is "" or the schema is `{}`. No tools (an
  empty vector) means the template's `tools` is falsy.
- `parameters` is written with its keys in iteration order. `JSON.parse`
  gives a `JSON.Object`, which keeps the order of the text; a plain
  `Dict` has an arbitrary order, so byte equality with Python needs an
  order-keeping value. Numbers are written as Python writes them
  (`1.0`, `1e-05`, `1e+16`, large integers in full), strings with
  Python's escapes and non-ASCII kept (DEL and U+2028 are not escaped).

A consequence that `generate.jl` relies on: rendering a conversation
again after a turn does not always extend the previous prompt (Qwen3
drops the reasoning of turns before the last user message). The context
therefore compares token lists and keeps only the common prefix
(section 14).

## 10. `parser.jl`

Turns the text a model generates into events, incrementally.

```julia
abstract type ParseEvent end
struct TextEvent      <: ParseEvent; text::String end
struct ReasoningEvent <: ParseEvent; text::String end
struct ToolCallEvent  <: ParseEvent; call::ToolCall end

StreamParser(family::Symbol; reasoning = false)
feed!(p::StreamParser, text) -> Vector{ParseEvent}
finish!(p::StreamParser) -> Vector{ParseEvent}
```

`reasoning = true` starts the stream inside a thinking block, for a
prompt that already ends with `<think>\n`.

For `:qwen3`: `<think>` to `</think>` is reasoning, `<tool_call>` to
`</tool_call>` holds one JSON object `{"name": ..., "arguments": {...}}`,
everything else is text. The parser is a state machine with three modes
(text, reasoning, tool call), as follows.

- The result does not depend on how the text is cut into pieces (tested
  for every cut of every test text and for random cuts). Consecutive
  events of one kind may be merged or split differently; what is
  guaranteed is the concatenation per kind and the list of calls.
- Text and reasoning are emitted as early as possible. Held back is only
  a suffix of the input that is a proper prefix of a tag that matters in
  the current mode (text: `<think>`, `<tool_call>`, `</think>`;
  reasoning: `</think>`), and the newlines of the whitespace rule.
  Inside a tool call everything is held until `</tool_call>`.
- Whitespace, mirroring the template, so that a parsed turn renders back
  to the tokens that were generated:
  - Reasoning has its leading and trailing newlines removed (the
    template's `strip('\n')`); newlines inside stay. `<think>\n\n</think>`
    gives no reasoning event.
  - Text has its leading newlines removed at the start of the stream and
    after `</think>` and after `</tool_call>` (`lstrip('\n')`).
  - Exactly one newline directly before `<tool_call>` is not text (the
    template writes it between the text and the first call, and between
    calls); a second one stays in the text. Newlines before `<think>`
    are text.
  - Newlines after `</tool_call>` are dropped until text starts; a final
    newline of the text, not followed by a call, stays.
  - So: for generated text `<think>\nR\n</think>\n\nT` followed by
    `\n<tool_call>...</tool_call>` per call (no `\n` before the first if
    `T` is empty), with `R` and `T` not starting with a newline and `R`
    not ending with one, the assistant message
    `ChatMessage(:assistant, T; reasoning = R, tool_calls = ...)` renders
    as exactly that text followed by `<|im_end|>\n`. With thinking off
    the `<think>...</think>\n\n` part is in the prompt, not generated.
    Other texts are rewritten into this form.
- Tags that do not fit are literal: `</think>` in text mode (no block was
  opened), `</tool_call>` in text mode, and `<think>` or `<tool_call>`
  inside reasoning are text or reasoning as written. A second `<think>`
  in text mode opens another reasoning block; its reasoning is appended
  to the first. Text before `<think>` stays text.
- A tool call is emitted whole when its closing tag arrives. Its
  `arguments` is the exact JSON text the model wrote for the object
  (found with a small scanner after the whole block has been checked
  with `JSON.parse`; if the scanner fails the object is written again in
  Python's `json.dumps` format); its `id` is "". A block that is not
  `{"name": string, "arguments": object}`, or is still open at `finish!`
  and does not parse, is emitted as text, tags and the newline before
  the opening tag included, so that nothing the model wrote is lost. A
  block that is still open at `finish!` but parses is a call.
- `finish!` releases everything held back (an unfinished tag becomes
  text; reasoning loses its trailing newlines) and returns nothing when
  called again. `feed!` after `finish!` raises `ArgumentError`.

## 11. `ops/reference.jl`

The operations of a Llama-family decoder, on `Array{Float32}`. The
Metal extension adds methods of the same functions for `MtlArray`.

```julia
linear(Wt, x)                 # Wt' * x; x is (in,) or (in, T)
rmsnorm(x, w, eps)            # along the first dimension
swiglu(gate, up)              # silu.(gate) .* up
embed(E, tokens)              # (hidden, T); tokens are 0-based

struct RopeTable{A}
    cos::A                    # (head_dim ÷ 2, positions)
    sin::A
end
rope_table(head_dim, theta, positions) -> RopeTable
rope!(x, table, p0)           # x is (head_dim, heads, T), in place

attention(q, k, v, n) -> (head_dim, heads, T)

_add(a, b)                    # a + b
_store!(dst, src, p0)         # dst[:, :, p0 + 1:p0 + T] = src
```

- `rmsnorm`: `x .* w ./ sqrt(mean(x .^ 2) + eps)` over the first
  dimension, for each column (or each head and column).
- `rope!` rotates the vectors at positions `p0, p0 + 1, ...`. With
  `h = head_dim ÷ 2` and `angle(i, p) = p / theta ^ ((i - 1) / h)` for
  `i` in `1:h`, component `i` pairs with component `i + h` (not with
  its neighbour): `x[i] <- x[i] cos - x[i + h] sin` and
  `x[i + h] <- x[i + h] cos + x[i] sin`. The table is computed in
  `Float64` and rounded once to `Float32`; it covers the positions
  `0:positions - 1`, and `rope!` raises `ArgumentError` outside it.
- `attention`: `q` holds the queries of the last `T` of `n` positions;
  `k` and `v` are `(head_dim, kv_heads, capacity)` with `capacity >= n`
  and the first `n` filled. Query `t` (1-based) sees keys `1 : n - T + t`.
  Scores are `q' * k / sqrt(head_dim)`, then softmax. Query head `j`
  (0-based) uses key head `j ÷ (heads ÷ kv_heads)`.
- `_add` and `_store!` are internal. `forward!` calls them for the sums of
  the residual stream and for writing the new keys and values into the
  cache (`p0` is the 0-based position of the first one), so that an
  extension can replace the broadcast and the view copy, which cost far
  more than a kernel launch on the GPU, with one kernel each.

## 12. `cache.jl`

```julia
mutable struct KVCache{A}
    k::Vector{A}              # per layer: (head_dim, kv_heads, capacity)
    v::Vector{A}
    len::Int                  # positions filled
    max_positions::Int        # the model's limit, for reserve!
end

KVCache(model; capacity = 4096)
Base.length(c), capacity(c)
reserve!(c, n)                # room for n positions; keeps the contents
truncate!(c, n)               # keep the first n positions
Base.empty!(c)
release!(c)                   # give the memory back now; c is unusable after
```

`KVCache(model; capacity)` is defined in `model.jl` (it needs `Model`);
`capacity` is clamped to `max_positions`, and the arrays are `Float32`
on the device of the model's embedding (`_cache_array(model.embed, dims...)`,
which is `similar(embed, Float32, dims...)`; the Metal extension adds
a method), also when the weights are 16-bit. `reserve!` grows geometrically (at least doubling) up to
`max_positions`, and raises `ArgumentError` beyond it, leaving the cache
as it was. `truncate!(c, n)` needs `0 <= n <= length(c)`, else
`ArgumentError`.

The garbage collector does not see the size of an array on the GPU, so
a dropped cache there can keep gigabytes until Metal.jl forces a
collection (at half of the GPU's working set or more). `release!(c)`
frees the arrays at once through the hook `_free!(A)` (nothing for an
`Array`; the Metal extension adds a method), and `reserve!` frees the
arrays it replaces the same way. A view or reshape of a GPU array holds
the memory too, and must be freed as well. `release!(ctx::Context)`
(`generate.jl`) releases the cache and empties `tokens`.

`_free!(A)` drops one reference to the memory of `A`, and `_free!(a, b,
...)` does the same for each. It does not wait for the GPU: a command
that is queued or running keeps the buffers it uses until it is done
(section 15). `A` must not be used afterwards, and neither must a
wrapper of it that was not freed too, since the buffer is gone when the
last reference is.

## 13. `model.jl`

```julia
struct LayerWeights{M, V}
    attn_norm::V
    q::M; k::M; v::M; o::M        # (in, out), as stored
    q_norm::V; k_norm::V          # over head_dim (Qwen3)
    mlp_norm::V
    gate::M; up::M; down::M
end

struct Model{M, V}
    config::ModelConfig
    embed::M                      # (hidden, vocab)
    layers::Vector{LayerWeights{M, V}}
    final_norm::V
    head::M                       # the same array as embed when tied
    rope::RopeTable
end

load_model(dir; device = :cpu) -> Model
forward!(model, cache, tokens; all_logits = false, trace = nothing)
```

`load_model` with `device = :cpu` gives a `Model{Matrix{Float32},
Vector{Float32}}`. It calls `_load_model(Val(device), dir)`; an
extension adds the method of its device (`:metal`, section 15). Without
that extension `:metal` raises `ArgumentError` saying that Metal.jl has
to be loaded.

`forward!` runs `tokens` (0-based ids) at positions `length(cache)` and
following, appends their keys and values to the cache, and returns the
logits of the last position, `(vocab,)`, or of all, `(vocab, T)`.
`trace`, if given, is called as `trace(name, array)` after the embedding
and after each layer, for finding where a port diverges. The names are
`"embed"` and `"layers.<i>"` with `i` the 0-based layer, as in the file;
the array of the last layer is before the final norm.

`forward!` raises `ArgumentError` for no tokens, an id outside
`0:vocab_size - 1`, or more positions than the cache can hold up to
`max_positions`, before it changes the cache. `load_model` raises
`FormatError` for a missing tensor or one of the wrong size, and
`ArgumentError` for a directory without weights or an unsupported
`head_dim` or head count (odd `head_dim`; `num_heads` not a multiple of
`num_kv_heads`); a name that `model_dir` finds is accepted for `dir`.

One layer of Qwen3, with `x` the hidden states:

```
a  = rmsnorm(x, attn_norm)
q  = rope(rmsnorm(heads(linear(q, a)), q_norm))
k  = rope(rmsnorm(heads(linear(k, a)), k_norm))    -> cache
v  = heads(linear(v, a))                           -> cache
x += linear(o, flat(attention(q, cache.k, cache.v)))
m  = rmsnorm(x, mlp_norm)
x += linear(down, swiglu(linear(gate, m), linear(up, m)))
```

where `x += y` is `x = _add(x, y)` and "-> cache" is `_store!` (section 11).

**Temporaries are freed as the pass goes** (`_free!`, section 12): every
array that `forward!` made, and every reshape of one, is freed after its
last use, including the ones that are only reshaped and the input of a
sum. The result (the logits) belongs to the caller. If `trace` is given,
the arrays it has been passed (`embed` and the output of each layer) are
not freed, since the caller may keep them. A test
(`test/test_metal_model.jl`) fails if a pass leaves arrays behind.

and at the end `logits = linear(head, rmsnorm(x, final_norm))`. There
are no biases. Tensor names in the file:
`model.embed_tokens.weight`, `model.layers.<i>.input_layernorm.weight`,
`model.layers.<i>.self_attn.{q,k,v,o}_proj.weight`,
`model.layers.<i>.self_attn.{q,k}_norm.weight`,
`model.layers.<i>.post_attention_layernorm.weight`,
`model.layers.<i>.mlp.{gate,up,down}_proj.weight`, `model.norm.weight`,
`lm_head.weight` (present even when tied; then it is not loaded).

## 14. `generate.jl`

```julia
mutable struct Context{M}
    model::M
    cache::KVCache
    tokens::Vector{Int32}         # exactly what the cache holds
end
Context(model; capacity = 4096)

prefill!(ctx, tokens; chunk = 512) -> logits of the last position

Base.@kwdef struct GenerationResult
    tokens::Vector{Int32}         # generated, without the end token
    text::String
    finish::Symbol                # :stop | :length | :stop_sequence | :interrupted
    prompt_tokens::Int
    cached_tokens::Int            # of the prompt, already in the cache
    prefill_seconds::Float64
    decode_seconds::Float64
end

generate(ctx, tokenizer, prompt_tokens;
    max_tokens = 1024, sampling = SamplingParams(), rng = default_rng(),
    stop = String[], on_text = nothing, should_stop = nothing,
    chunk = 512
) -> GenerationResult
```

- `prefill!` makes the context hold exactly `tokens`: it keeps the
  longest common prefix of `tokens` and `ctx.tokens`, truncates the
  cache to it, and runs the rest in chunks of at most `chunk`. When
  nothing is left to run (the context holds these tokens, or a longer
  list that starts with them) it steps back one token and runs that
  again, because the logits of the last position are needed. Empty
  `tokens`, `chunk < 1` and more tokens than the model's `max_positions`
  raise `ArgumentError` before anything changes. `tokens` may be
  `ctx.tokens` itself. A chunk is appended to `ctx.tokens` only after
  `forward!` has returned, and `forward!` changes the cache only when it
  succeeds, so an error (or an interrupt) leaves the chunks before it in
  the context and `ctx.tokens` equal to what the cache holds.
- `prefill!` and `generate` bring the logits to the CPU before they use
  them (`_host(logits)`, the identity for an `Array`; the Metal
  extension adds a method that copies from the GPU and frees the array
  it is given), so `prefill!` returns a `Vector{Float32}` and `sample`
  always sees one. The logits of the chunks of a prefill that are not the
  last, and of the end token's step, are freed (`_free!`) unused.
- `generate` prefills, then samples until an end token of the model
  (`ctx.model.config.eos_token_ids`, `:stop`), `max_tokens` (`:length`;
  0 is legal and returns after the prefill), a stop string
  (`:stop_sequence`) or `should_stop()` returning true (`:interrupted`).
  `max_tokens` is checked first, then the room in the context, then
  `should_stop`, before each token (also before the first). A stop string
  may be split over tokens and may begin inside a token; the text is cut
  before it and no part of it is ever passed to `on_text`. `stop` may be
  one string; an empty stop string raises `ArgumentError`.
- **Every sampled token is run through the model and appended to the
  context**, also the last one before `max_tokens` or a stop string, so
  `result.tokens` is always a part of `ctx.tokens` and the next turn
  reuses all of it (at the price of one decode step at the end).
- **The end token is appended to the context** (when there is room), not
  to `result.tokens` or `result.text`: the next turn's prompt has
  `<|im_end|>` after the answer, so one more token is reused.
- **The model's limit.** A prompt longer than `max_positions` raises
  `ArgumentError`. Generation ends with `:length` as soon as the context
  holds `max_positions` tokens, so `max_tokens` is effectively capped by
  `max_positions - length(prompt)`; this check comes before sampling, so
  an end token the model would have produced in the full context is not
  seen. The capacity of the cache is no limit: it grows (section 12).
- **Text.** The text is made with `Detokenizer(tokenizer; skip_special =
  false)`, so it is `decode` of `result.tokens` (up to a stop string):
  added tokens, special or not, appear literally. `<think>`, `</think>`,
  `<tool_call>` are in the text, as `StreamParser` needs them. The end
  tokens never are (they are not pushed), but another special token that
  the model generates, such as `<|endoftext|>` when it is not an end
  token, is written out. An unfinished UTF-8 sequence at the end becomes
  U+FFFD (`flush!`).
- `on_text(piece)` receives complete, valid UTF-8 text as it is
  produced, never an empty piece, held back only as far as the end of the
  text could still be the beginning of a stop string (the longest such
  suffix). The pieces joined are exactly `result.text`. Text held back
  when generation ends for another reason is released first.
- `prompt_tokens` is `length(prompt_tokens)`; `cached_tokens` is the
  length of the common prefix of the prompt and the context before the
  call, also when the whole prompt was cached (then one of them is run
  again). `prefill_seconds` is the time of `prefill!`; `decode_seconds`
  the rest, including the callbacks.
- A model type other than `Model` works if it has `forward!(model, cache,
  tokens)` returning the logits of the last position, `KVCache(model;
  capacity)` and `model.config` (the tests use a scripted stand-in).
  `chunk` is an addition to the first contract.
- **Reuse across turns in Qwen3.** The template renders an assistant
  turn before the last user message without its `<think>` block, also an
  empty one, so with `thinking = false` the prompt of turn 2 agrees with
  the context of turn 1 only up to `<|im_start|>assistant\n`, not
  through the answer (measured: 15 of 19 tokens). Reuse of the answer
  needs a prompt that contains the generated tokens, for example a turn
  that follows the end token directly.

## 15. `ext/lLLMMetalExt/`

Loads with `using Metal, lLLM` (Metal.jl 1.13 or later; the extension is
`ext/lLLMMetalExt/`, files `kernels.jl`, `ops.jl`, `load.jl`, `quant.jl`;
quantized weights are section 20).

```julia
load_model(dir; device = :metal) -> Model      # arrays are MtlArrays
```

- The model is a `Model` (section 13) whose arrays live on the GPU, and
  `forward!`, `KVCache(model; capacity)`, `Context`, `prefill!` and
  `generate` are the functions of sections 12 to 14, not copies: the
  extension adds methods of the operations of section 11 (and what else
  those functions call: `_add`, `_store!`, `_cache_array`, `_host`) for
  its array types.
- **Weights are 16-bit on the GPU; everything computed is `Float32`**:
  hidden states, the cache, the normalisations, the logits. `Float16`
  hidden states are not allowed, because the sum of squares in
  `rmsnorm` overflows at 256.
- `forward!` returns the logits as it computes them (an
  `MtlArray{Float32}`); `prefill!` and `generate` bring them to the CPU.
- Results are checked against the reference: the same `forward!` on the
  CPU with the same (rounded) weights.

**Array types.**

| what | type |
|---|---|
| matrices of a bfloat16 file | `MtlMatrix{Core.BFloat16, SharedStorage}` |
| matrices of a Float16 file | `MtlMatrix{Float16, SharedStorage}` |
| matrices of a Float32 or Float64 file | `MtlMatrix{Float16, SharedStorage}`, rounded |
| norm weights | `MtlVector{Float32, PrivateStorage}` |
| `Model.rope` | `RopeTable` of `MtlMatrix{Float32, PrivateStorage}` |
| activations, logits, cache | `MtlArray{Float32, N, PrivateStorage}` |

A bfloat16 or Float16 file is not copied: the bytes of the mapped file
become a Metal buffer (`unsafe_wrap(MtlArray, ...)`, as measured in
`docs/measurements.md`, section 2) and are viewed as `BFloat16` (a
`reinterpret`). The kernels read two weights per 32-bit word, so this
needs the tensor to start at a multiple of 4 bytes in the file, as in
the model files seen so far; a tensor that does not is copied to the
GPU instead. A matrix with an odd number of inputs raises
`ArgumentError`. A Float32 file (the test models) is rounded to
`Float16`, and a value that does not fit raises `FormatError`.
Activations are private to the GPU: with `Metal.allowscalar(false)` a
scalar index is an error and the CPU never reads memory that a running
kernel writes. The embedding of a tied head is the same array as the
head.

**Kernels.** Each is a function in `kernels.jl`, launched from `ops.jl`
with the compiled object kept in a dictionary (`@metal` looks it up on
every call, which cost 40 µs in the attention kernel):

- `gemv_kernel!` (`linear` of one column): a simdgroup per output, 4 per
  threadgroup of 128, each lane 4 consecutive 32-bit words (8 weights)
  per step, accumulated in `Float32`, summed with `simd_shuffle_xor`. For
  `T > 1` columns `linear` uses the library product
  (`mul!(y, Wt', x)` with `Wt` a `BFloat16` or `Float16` matrix and `x`
  `Float32`).
- `rmsnorm_kernel!`: a threadgroup per column (or per head and column),
  1 simdgroup for 256 rows or fewer, else 4.
- `rope_kernel!`, `swiglu_kernel!`, `add_kernel!`, `store_kernel!`,
  `embed_kernel!`: one thread per element.
- `attention_split_kernel!` and `attention_merge_kernel!` (one query and
  1024 keys or more): the keys are cut into pieces of at least 256, up to
  `160 ÷ kv_heads` of them. A threadgroup of 16 simdgroups takes one
  key-value head and one piece; the query heads that share the key-value
  head (`heads ÷ kv_heads`, which must divide 16, else the next kernel is
  used) take a simdgroup each per stream of keys, so that the keys are
  read once for the group. Each piece leaves its weighted sum of values,
  largest score and denominator in a small workspace; the merge kernel
  combines them. Two keys per step.
- `attention_kernel!` (one query, or `head_dim` above 128): a
  threadgroup per (query head, query position), with `S` simdgroups (16
  for one query, 4 otherwise). Each walks its share of the keys
  `1 : n - T + t` with an online softmax (a lane holds `head_dim / 32`
  components of the query and the output); the `S` partial results are
  combined in threadgroup memory.
- `attention_mma_kernel!` (several queries, `head_dim` a multiple of 8 up
  to 128): a threadgroup of 4 simdgroups per (query head, 32 queries), a
  simdgroup per 8 queries. The scores of 8 queries against 32 keys are
  four `8 x 8` matrix products per 8 components (`simdgroup_matrix`,
  `Float32`), loaded straight from the arrays (the kernel gets their 2-D
  reshapes `(head_dim * heads, T)` and `(head_dim * kv_heads, capacity)`;
  the reshapes are freed after the launch). The weights go through
  threadgroup memory: a lane takes one of the 8 queries and a quarter of
  the keys, the maximum and the sum are shuffled between the 4 lanes of a
  query, and the running sums so far are corrected by a product with a
  diagonal matrix. Only the keys that all 8 queries of a block see are done
  this way (keys `1 : 8 * floor(vis / 8)` with `vis` the visibility of the
  first query), so no mask and no read past the filled part is needed; the
  at most 15 keys after them are added query by query with the scalar
  online softmax, continuing from the state of the first part. Queries
  after `8 * (T ÷ 8)` (and all of them for `T < 8`) go to the next kernel,
  which takes an offset of the first query.
- `attention_block_kernel!` (several queries, `head_dim` up to 128): a
  threadgroup of 4 simdgroups per (query head, 4 queries). A simdgroup
  takes 32 keys at a time: lane `i` scores key `i0 + i`, the 32 weights
  go round by shuffles, and each lane adds up the values of its own
  components. It was 1.4 times faster than the first kernel for a
  2000-token prefill, because the first does a 5-step reduction and two
  `exp` per key.

  **None has a score array**: prefill needs memory for the output only,
  however long the chunk and the cache (decode: a workspace of
  `(head_dim + 2) * heads * pieces` floats). `head_dim` is a type
  parameter of the attention kernels: read at run time from the array
  size, the guards of the loops made them 2 to 4 times slower.

No kernel synchronises with the CPU, and `forward!` allocates only the
activations (a `similar` of a private array, about 2 µs) and frees them
again (section 13). The ops free the reshapes they make themselves
(`rmsnorm`, `linear` of one column, `attention`, `embed`'s index array).
`_free!` does not synchronise either: Metal.jl 1.13 with the Metal 3
command API (`Metal.COMMAND_API == :metal3`, the default on this machine)
retains the buffers of a command buffer when the command is encoded, so a
buffer that a queued kernel uses stays until the kernel is done, and
`unsafe_free!` only drops one reference. With the Metal 4 API Metal.jl
defers the release itself (`defer_release!` in `pool.jl`). The only
synchronisation of a decode step is the copy of the logits.

**What is not done.** There is no GPU argmax (the copy of the logits and
`sample` cost 0.45 ms of 7 ms, `docs/measurements.md`), no 4-bit
weights, no fused kernels beyond the above, and the prefill attention
is still `Float32`: a 16-bit cache would halve the traffic of a decode
step (`docs/measurements.md`, section 7).

## 16. The sLLM backend (removed)

Milestone 3 had an extension, `ext/lLLMsLLMExt/`, that ran the models
inside the sLLM process. Milestone 3b replaced it: sLLM's `local`
backend is in sLLM (`src/backends/local.jl`, `local_session.jl`) and
runs `lllm` as a process (`docs/protocol.md`; section 17 here). lLLM has
no code that knows sLLM, and no dependency on it. The extension is in
the history up to commit `120b7c4`.

## 17. `serve.jl`, `serve/` and `app/lllm.jl` (milestone 3b)

The process side of `docs/protocol.md`; read that for the wire format.
Files: `serve/wire.jl` (error kinds, output lines, request validation),
`serve/server.jl` (the server), `serve/main.jl` (command line).
`app/lllm.jl` and `bin/lllm` start it.
`lllm quantize MODEL [--bits 4|5|6|8] [--group N] [--models-dir DIR]`
(`serve/main.jl`) calls `quantize_model` (section 20): progress on standard
error, the directory of the result on standard output.

```julia
serve(input::IO, output::IO; device = "auto", memory_gb = 8.0,
      max_context = nothing, models_dir = hf_cache_dir(),
      loader = nothing, gpu_bytes = nothing) -> Nothing
serve_connect(path; interval = 1.0, device = "auto", memory_gb = 8.0,
              max_context = nothing, models_dir = hf_cache_dir(),
              loader = nothing, gpu_bytes = nothing) -> Nothing
main(args; input = stdin, output = stdout, gpu_bytes = nothing,
     loader = nothing, interval = 1.0) -> Int
    # 0, 1 (failure) or 2 (command line)
```

- State is in two structs. `_Shared` outlives a connection: the options,
  the device, the loaded models and the counter of call ids. `_Server` is
  one connection: its output, the queue, the requests, the sessions and
  their caches. `serve` and `serve_connect` both build a `_Shared` and call
  `_serve_stream!(shared, input, output)` for each stream; they differ in
  the loop around it.
- `serve_connect` is section 9 of the protocol: `Sockets.connect(path)`;
  an `IOError` (no file, refused) is waited out, `interval` seconds at a
  time, with one message on standard error per waiting spell. A
  connection that ends without `shutdown` has, when `_serve_stream!`
  returns, stopped and awaited every generation task, freed every
  session's cache and kept the models; only then does the loop connect
  again, so no task of an old connection can write to a new one (each
  connection has its own output). `shutdown` frees the models and returns.
  A read that fails with an `IOError` counts as the end of the input.
- `ready` carries `"pid"` in both forms.
- Signals are Julia's own: SIGINT and SIGTERM end the process at once
  (exit status 130 and 143 in a shell; the stack is printed to standard
  error), without freeing anything; the client sees the end of the
  connection.

- `serve` writes `ready`, reads one JSON object per line until `shutdown`
  or the end of the input, and returns. `loader(native, device)` returns
  `(model, tokenizer)` or `nothing` and replaces loading from disk (tests
  use it). `gpu_bytes()` gives the number for `status`; `nothing` there
  gives `null`. `device = "auto"` is Metal when the extension is loaded,
  else CPU; `"metal"` without it is an `ArgumentError`.
- State is one `Threads.Condition`. A FIFO queue of generate requests,
  one running at a time (no batching), each in a `Threads.@spawn` task.
  The reader runs on an interactive thread when there is one, so
  `status`, `models`, `cancel` and `release` are answered during a
  generation. A request is checked when it is read, so a bad one fails
  at once; it is then queued.
- Every output line is written whole under one lock, with U+2028 and
  U+2029 escaped. The terminal line of a request is written after it is
  out of the books, so a client may reuse the session at once.
- Sessions: a session name keeps a `Context` (the KV cache) per model.
  `cached_tokens` is the common prefix of the new prompt and the cache,
  at most the prompt length minus 1. A generate without `session` frees
  its cache at the end. A failed generate drops its session's cache. The
  memory budget (`memory_gb`) counts KV-cache bytes; after a turn the
  least recently used caches of sessions that are not running are freed
  until the sum fits, but the session that just finished is kept, so one
  session may exceed the budget alone.
- Prefill runs in pieces of 512 tokens with the cancel flag checked
  between them. `cancel` of a waiting request ends it with `finish`
  `interrupted` and no `start`; of a running one, at the next token or
  prefill piece. `shutdown` and the end of the input end every running and
  waiting request as `interrupted`, then free the caches (`release!`),
  then answer `shutdown`.
- `call_id` is `call_<nonce>_<n>`: unique for the life of the server.
- `context_window` in `models` is the model's `max_positions`, capped by
  `max_context`; `null` when the configuration cannot be read.

**Process.** `bin/lllm` is a shell script (follows symbolic links) that
runs `julia --project=app -t ${LLLM_THREADS:-2},1 app/lllm.jl`: two
default threads and one interactive (measurements, section 8: the GPU
decode rate does not depend on the count). When `JULIA_DEPOT_PATH` and
`JULIA_LOAD_PATH` are set and equal, it unsets both: a compiled Julia
application such as `sllm` gives its children its own directory for both,
which holds no packages, and `julia` then does not find lLLM. A depot set
by the user alone is left as it is. `app/lllm.jl` parses the command
line; for `serve` it keeps a duplicate of descriptor 1 for the protocol and
points descriptor 1 and Julia's `stdout` at standard error before it
loads Metal.jl (`--device cpu` never loads it; `auto` goes on without it
after a warning; `metal` exits 1). `models` and `--version` never load
Metal.jl. `gpu_bytes` is `Metal.device().currentAllocatedSize`.

Tests: `test/test_serve.jl` (stand-in models over in-process pipes,
`test/serve_helpers.jl`), `test/live_serve.jl` and
`test/live_serve_connect.jl` (`bin/lllm serve` children with Qwen3-0.6B,
the second over a socket; `LLLM_LIVE=1`; need `app/` instantiated).
Benchmark: `bench/serve.jl`.

## 18. `app/`: the compiled `lllm` (milestone 7)

User documentation is `docs/app.md`; measurements are in section 9 of
`docs/measurements.md`.

```
app/Project.toml       package lLLMApp: lLLM (path ".."), Metal
app/src/lLLMApp.jl     command(args)::Int, julia_main()::Cint
app/lllm.jl            what bin/lllm runs from a checkout (not compiled)
app/precompile_app.jl  the precompile run
app/fixture.jl         write_model: a small random Qwen3 as a directory
app/build.jl           julia --project=app/builder app/build.jl [<dir>]
app/builder/Project.toml   PackageCompiler (this environment only)
app/launcher.sh        becomes bin/lllm of the bundle
app/smoke.jl           julia --project=. app/smoke.jl <bundle>/bin/lllm
app/measure.jl         cold-start timings of a given `lllm`
```

- `lLLMApp.command(args) -> Int` is `app/lllm.jl` with Metal.jl in the
  image: for `serve` it claims standard output first (`lLLM._claim_stdout`);
  `--device cpu` never calls Metal.jl; `--device auto` with
  `Metal.functional()` false appends `--device cpu` to the arguments after
  a warning; `--device metal` then prints a message and returns 1. `models`
  and `--version` leave standard output alone. `julia_main` calls
  `command(ARGS)` and turns an uncaught error into exit code 1.
- `build.jl` calls `PackageCompiler.create_app` with `incremental = false`,
  `filter_stdlibs = true`, the precompile file, and the executable named
  `lllm-bin` (the `executables` keyword); then copies `launcher.sh` to
  `bin/lllm` and the repository's `LICENSE`, when there is one, to
  `share/licenses/lLLM`. Output: `<dir>/lllm/{bin,lib,libexec,share}`.
  The CPU target is `apple-m1` (`LLLM_CPU_TARGET` overrides it).
- `launcher.sh` follows symbolic links, sets `JULIA_NUM_THREADS` to
  `${LLLM_THREADS:-2},1` and `exec`s `lllm-bin` beside it. The executable
  adds its own `share/julia` to `JULIA_DEPOT_PATH` and `JULIA_LOAD_PATH`
  (PackageCompiler's launcher); values that are already set are kept in
  front, so a parent that sets both (sLLM) does no harm.
- The precompile run needs no model and no network. It makes its models
  with `write_model` (random weights, the tiny tokenizer of
  `test/fixtures`), drives `lLLM.main` through pipes, and replaces the
  logits of a model made for the purpose by a script for the reasoning and
  tool-call turns (`Scripted`, in the file). The GPU part is optional: it
  is skipped without `Metal.functional()` or with `LLLM_PRECOMPILE_GPU=0`,
  and an error in it is printed and does not fail the build. At the end
  `lLLMMetalExt.KERNELS` is emptied: it holds the launched kernels with
  the pipeline objects of the build process, which must not be in the
  image (the kernels' compiled code stays, in Metal.jl's own caches).
- Nothing that depends on the machine of the build is kept: no model is
  loaded at load time and none is held in a global; the scratch directory
  of the precompile run is removed.
- Tests: `app/smoke.jl` (a bundle, no GPU, no model);
  `test/live_serve.jl` and `test/live_serve_connect.jl` take the command
  from `LLLM_BIN` (default `bin/lllm`).

## 19. The documentation site

The documents are the Markdown files of `docs/`, written to be read as
plain files and on GitHub. The site at
<https://jblaschke.github.io/lLLM.jl> is made from them and from the
docstrings by Documenter.

```
docs/Project.toml   Documenter and lLLM (path ".."): this environment only
docs/make.jl        julia --project=docs docs/make.jl
docs/site/index.md  the first page of the site
docs/site/api.md    the library reference: @autodocs blocks, by source file
docs/_stage/        made by make.jl: Documenter's source (ignored by git)
docs/build/         made by make.jl: the site (ignored by git)
```

- `make.jl` copies the documents named in its lists `USING` and
  `DEVELOPMENT` to `docs/_stage`, adds the pages of `docs/site`, and runs
  `makedocs` and `deploydocs`. In a copy, the name of another document,
  written as code (as `docs/guide.md` is here), becomes a link, except
  in code blocks. A new document appears on the site when it is added to
  one of the two lists; `docs/implementation.md` is not a page, its name
  links to GitHub.
- Documenter reads Markdown as Julia does: two backticks around a text
  make it mathematics, not code. The documents do not use them.
- The build fails when an exported name has a docstring that no block of
  `docs/site/api.md` includes (`checkdocs = :exports`) or when a link
  between pages is broken. A new source file with exported names needs
  its name in a `Pages` list of `api.md`.
- `.github/workflows/docs.yml` runs it: a push to `main` deploys `dev` to
  the branch `gh-pages`, a tag `v*` deploys `v<version>` and `stable`, a
  pull request only builds.

## 20. `quantize.jl`: quantized weights (milestone 4)

```julia
quantize_model(source; bits = 5, group = 64, dest = nothing,
    cache = hf_cache_dir(), progress = nothing, range = :search,
    classes = (;)) -> String            # the directory of the result
QuantizedMatrix(codes, params, in, bits, group)
```

`lllm quantize MODEL [--bits 4|5|6|8] [--group N] [--models-dir DIR]` is
`quantize_model` as a command (section 17). `QuantizedMatrix` and
`quantize_model` are exported; `quantize_matrix`, `dequantize` and the
rest are internal. The default width is the constant `DEFAULT_BITS`.

**The scheme.** A weight matrix, stored `(in, out)`, is quantized for each
output in groups of `group` consecutive inputs. A group has a scale and an
offset, `Float16`, and each weight a code of `bits` bits (4, 5, 6 or 8):
`w = scale * code + offset`. That is `bits + 32 / group` bits a weight
(5.5 at 5 bits and group 64), with no padding. `group * bits` must be a
multiple of 32 (so that the codes of a group fill whole words) and `in` a
multiple of `group`; otherwise `ArgumentError`. Every two-dimensional
weight is quantized, the embedding and an untied head included; the norm
weights stay `Float32`. `classes = (embed = 8, attention = 8, mlp = 8)`
gives other widths to those weights; the file records the width of each
tensor, so the result loads like any other. A mix is never the default.

`range = :search` (the default) tries narrower ranges than the smallest
and largest weight of a group and refits scale and offset by least
squares to the codes; it is never worse than `:minmax` and the file does
not depend on it. A scale may be zero (a constant group). Nothing may
assume a scale is positive: the layout is MLX's, whose scales can be
negative.

**The file.** A model directory like any other (`config.json`,
`generation_config.json`, `tokenizer.json`, `tokenizer_config.json`
copied) with one `model.safetensors`. Its `__metadata__` has
`format = "lllm-quant"`, `version = "1"`, `bits` (the default width),
`group`, `range`, `source` (`org/name@commit`) and, when `classes` was
used, `classes`. A file of a newer version, an unknown width, tensors
that do not fit each other or a missing tensor raise `FormatError`. For
each quantized weight `NAME` (for example
`model.layers.0.self_attn.q_proj.weight`) there are two tensors:

| tensor | dtype | file shape | as a Julia array |
|---|---|---|---|
| `NAME.codes` | `U32` | `[out, words]`, `words = in * bits / 32` | `(words, out)` |
| `NAME.params` | `F16` | `[out, groups, 2]`, `groups = in / group` | `(2, groups, out)`: scale, then offset |

The tensors the file has for weights that are not quantized (the norms)
keep their names and `F32`. The width of a tensor is `32 * words / in`;
the metadata gives the group size.

The codes of one output (one column of `codes`) are one continuous
stream of bits: the first code is in the lowest bits of the first word,
code `k` (0-based) is at stream bits `bits * k` to `bits * k + bits - 1`,
and a code that crosses a word boundary continues in the lowest bits of
the next word. For 4 and 8 bits no code crosses a word. This is how
MLX's `pack_and_quantize` packs for every width, so a reader of MLX files
(milestone 8) maps their arrays onto these without repacking: groups
along the inputs, scale and bias in the weights' type, `w = scale * code +
bias`. `params` read as `UInt32` is `(groups, out)` with the scale in the
low 16 bits; that is how the GPU reads it. The safetensors header is
padded to a multiple of 8 bytes, so that the 32-bit words of the mapped
file are aligned (`U32` is an element type of section 3).

**Types.** `QuantizedMatrix{C, P}` holds `codes::C` (`(words, out)`
`UInt32`), `params::P` (`(groups, out)` `UInt32`), `in`, `bits` and
`group`; `size` is `(in, out)`. On the CPU the arrays are views of the
mapped file; on the GPU they are `MtlMatrix{UInt32}` (the file's pages
wrapped when aligned, else copied).

**CPU.** `load_model(dir; device = :cpu)` of a quantized model gives the
plain `Model` of section 13 with every weight expanded to `Float32`
(`dequantize`). That is the reference; the reference operations do not
change. `quantize_matrix(W; bits, group, range)` works on one matrix;
`quantize_model` works tensor by tensor on the mapped source and writes
the result under another name, renamed when complete, with `refs/main`
last. A model that is already quantized raises `ArgumentError`.

**GPU** (`ext/lLLMMetalExt/quant.jl`). `load_model(dir; device = :metal)`
keeps the codes packed; `linear`, `linears` and `embed` have methods for
the GPU `QuantizedMatrix`.

- `linear` of one column is `qgemv_kernel!`, from the probe of
  `docs/measurements.md` section 1. The unit of work is what packs
  evenly, `lcm(bits, 32)` bits: 1 word of 8 codes (4 bits), 5 words of
  32 codes (5), 3 words of 16 (6), 1 word of 4 (8). Inside a unit every
  code is at a fixed place, so a code that crosses two words is two
  shifts and an `or` with constants, and the sum over a unit unrolls
  (an unrolled sum matters: a loop over the terms made the kernel 3
  times slower). A lane takes `nu` whole units a step, a simdgroup
  computes `c` outputs, a threadgroup holds `s` simdgroups (`Q_TUNE`,
  for each width). The offset term needs the sum of `x` over each group,
  computed once by `group_sums` (and shared by q, k, v and by gate, up,
  through `linears`, when their group and width agree: the sums are
  divided by the units in a group, which depends on the width), and is
  added once for each unit.
- Several columns (prefill): `expand_kernel!` writes the matrix as
  `Float16` into one scratch array, kept between calls and as large as
  the largest matrix used (`scratch_bytes()`, `release_scratch!()`), and
  the library product follows. A thread of the kernel writes one group
  (a thread for each weight was 6 to 8 times slower; section 10 of the
  measurements). **Prefill therefore uses the expanded
  weights rounded to `Float16`, and decode the unrounded ones.** The test
  compares a chunk with a CPU model whose weights are rounded to
  `Float16` (embedding not rounded; the head only for the product on all
  columns). Measured on the 0.6B (31-token prompt, logits up to 26.6):
  the GPU chunk differs from the CPU model (unrounded) by 0.012 to 0.016
  at all widths (5 bits 0.016, 6 bits 0.0127), one token by 2e-4 to 4e-4.
  Whether expanding to `Float32` instead costs speed is not measured and
  is open; prefill stays on `Float16`.
- `embed` expands the columns it needs (`qembed_kernel!`).

**Tests.** `test/test_quantize.jl` (offline: packing for all widths,
errors, a made-up model, the command), `test/test_metal_quant.jl` (GPU
against CPU at all widths, one token and a chunk; matrices of different
widths on one column), `test/live_serve_quant.jl` (`LLLM_LIVE=1`:
Qwen3-0.6B quantized into a temporary cache and served by `bin/lllm serve
--models-dir`; greedy text against the CPU, GPU memory below the 16-bit
weights, a tool call and its continuation).
