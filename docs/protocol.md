# The `lllm serve` protocol, version 1

lLLM runs as its own process, and a client (sLLM's `local` backend is
the first) talks to it in JSON lines. The two are joined in one of two
ways: the client starts `lllm serve` as a child and uses the child's
standard input and output, or the user starts `lllm serve --connect` and
it connects to a socket the client listens on (section 9). The second
way lets lLLM be stopped, updated and started again while the client
keeps running. The model weights, the GPU and the KV caches belong to
the `lllm` process; the conversations belong to the client. This
document is the contract between the two; `docs/architecture.md`,
section 17, says how lLLM implements its side.

Why a process and not a library inside the client: the client stays
small and does not load Metal.jl; a fault on the GPU ends one child and
not the server that other backends go through; the client can stop the
child to give its memory back; each side is updated without the other.

## 1. Transport

- The protocol runs on one stream in each direction: the child's
  standard input and output, or the two directions of a socket (section
  9). Sections 1 to 6 are the same for both; they say "child" for the
  `lllm` process either way.
- The client writes requests and reads the answers. Each message is one
  JSON object on one line, UTF-8, ended by `\n`. A line break inside a
  string is written as the JSON escape.
- The stream to the client carries nothing but these lines. Logs,
  warnings and everything a library prints go to standard error, as
  free text.
- One child serves any number of sessions. Requests may be sent at any
  time; lines that belong to different requests may interleave, and the
  lines of one request keep their order.
- A member that a reader does not know is ignored, so that members can
  be added without a new version.

## 2. Start and end

When it can take requests, the child writes

```json
{"event":"ready","protocol":1,"version":"0.1.0","device":"metal"}
```

`device` is `"metal"` or `"cpu"`: where models will be loaded. The line
may carry `"pid"`, the child's process id, for the client's log. A model
is loaded by the first `generate` that names it and stays loaded. A
client that reads another `protocol` number than it knows must stop the
child (over a socket: send `shutdown`, then close).

The child ends, with exit code 0, after a `shutdown` request or when its
standard input reaches the end. Before it ends it stops every running
generation (each stream gets its `end` with `"finish":"interrupted"`)
and frees its GPU memory. A client that needs the child gone sooner may
kill it: no state is lost that the client needs. A client that sends a
termination signal must not wait for the exit without a limit, and sends
a kill signal when the limit passes: a Julia process that receives
SIGTERM while it is already exiting can hang in its exit (seen with
Julia 1.13.5). Over a socket the end of the connection does not end the
process (section 9).

## 3. Requests and their answers

Every request has `"id"`, a string the client chooses, unique among the
requests that are not finished, and `"op"`. Every line the request
causes carries the same `"id"`. A request ends with exactly one terminal
line: `result`, `end` or `error`.

### `models`

```json
{"id":"1","op":"models"}
{"id":"1","event":"result","models":[{"name":"Qwen/Qwen3-4B","context_window":40960,"loaded":false}]}
```

The models found in the cache directory. `context_window` is the number
of positions a conversation may fill (the model's own, or `--max-context`
if that is less); it is `null` when the model's configuration cannot be
read.

### `status`

```json
{"id":"2","op":"status"}
{"id":"2","event":"result","device":"metal","loaded":["Qwen/Qwen3-4B"],"sessions":2,"cache_bytes":2415919104,"budget_bytes":8589934592,"gpu_bytes":10490000000,"running":1,"waiting":0}
```

`sessions` counts the sessions that hold a cache, `cache_bytes` their
sum, `budget_bytes` the limit of `--memory-gb`, `gpu_bytes` what the GPU
device has allocated for this process (`null` on the CPU), `running` and
`waiting` the `generate` requests in each state.

`models` and `status` are answered while a generation runs.

### `generate`

```json
{"id":"7","op":"generate","session":"ses_a","model":"Qwen/Qwen3-4B",
 "messages":[...],"tools":[...],"thinking":true,
 "max_tokens":1024,"temperature":0.7,"top_p":0.8,"seed":1,"stop":["\n\n"]}
```

(One line on the wire; wrapped here to be read.)

| Member | | Meaning |
|---|---|---|
| `model` | required | `org/name` as `models` lists it, or a directory path. |
| `messages` | required | The whole conversation so far, section 4. Not empty. |
| `session` | optional | Names the KV cache to continue, section 5. Without it the cache is freed when the request ends. |
| `tools` | optional | The tools the model may call, section 4. Default none. |
| `thinking` | optional | Whether the model reasons before it answers. Default `true`. |
| `max_tokens` | optional | Most tokens to generate, at least 1. Default: the room left in the context. |
| `temperature`, `top_p` | optional | Sampling; default the model's own (`generation_config.json`). `temperature` 0 is greedy. |
| `seed` | optional | An integer; the same request with the same seed gives the same tokens. |
| `stop` | optional | Strings that end the answer; none is empty. |

The stream that answers it:

```json
{"id":"7","event":"start","prompt_tokens":6173}
{"id":"7","event":"reasoning","text":"The user wants the file. "}
{"id":"7","event":"text","text":"I will read it."}
{"id":"7","event":"tool_call","call_id":"call_3f9a1c","name":"read","arguments":"{\"path\":\"notes.txt\"}"}
{"id":"7","event":"end","finish":"tool_calls","usage":{"prompt_tokens":6173,"cached_tokens":0,"output_tokens":41}}
```

- `start` is written when the request has its turn, the model is loaded
  and the prompt is known to fit; the prefill begins after it. A request
  that waits for its turn has written nothing yet.
- `text` and `reasoning` carry pieces in the order the model wrote them;
  a piece is never empty. The client joins them.
- `tool_call` carries one complete call. `arguments` is a string that
  holds a JSON object as the model wrote it (`"{}"` when it wrote none).
  `call_id` is made by the child and is unique within the child's life.
- `end` closes the stream. `finish` is `"stop"` (the model ended its
  turn), `"length"` (`max_tokens` or the context was used up),
  `"stop_sequence"`, `"tool_calls"` (the model ended its turn and the
  stream held at least one `tool_call`) or `"interrupted"` (a `cancel`,
  or the child is shutting down). In `usage`, `prompt_tokens` is the
  length of the prompt, `cached_tokens` how many of them came from the
  session's cache without being run, `output_tokens` what was generated.
  After `"interrupted"` the pieces sent so far stand, and `usage` counts
  what was done.

A request that cannot be served ends with `error` instead, at any point
of the stream (section 6).

The child may run one generation at a time and make the others wait, in
the order they arrived (version 1 of lLLM does); the protocol does not
depend on it.

### `cancel`

```json
{"id":"8","op":"cancel","target":"7"}
{"id":"8","event":"result","found":true}
```

Stops the `generate` request `target`, running or waiting: its stream
ends with `end`, `"finish":"interrupted"`, within about a second. The
`result` may come before or after that `end`. `found` is `false`, and
nothing else happens, when no unfinished request has that id.

### `release`

```json
{"id":"9","op":"release","session":"ses_a"}
{"id":"9","event":"result"}
```

Frees the cache of a session; the client sends it when a conversation is
over. A session the child does not know is not an error. A session with
an unfinished `generate` is an `error` of kind `invalid_request`: cancel
first, and wait for the `end`.

### `shutdown`

```json
{"id":"10","op":"shutdown"}
{"id":"10","event":"result"}
```

The child then ends as section 2 says.

## 4. Messages and tools

```json
{"role":"system","content":"You are a coding agent."}
{"role":"user","content":"Read notes.txt."}
{"role":"assistant","content":"I will read it.","reasoning":"The user wants the file. ",
 "tool_calls":[{"id":"call_3f9a1c","name":"read","arguments":"{\"path\":\"notes.txt\"}"}]}
{"role":"tool","tool_call_id":"call_3f9a1c","content":"The password of the day is marzipan-42."}
```

- `role` is `system`, `user`, `assistant` or `tool`; `content` is a
  string (text only; version 1 has no images).
- An assistant message may have `reasoning` (a string) and `tool_calls`
  (each with `id`, `name` and `arguments`, the last a string as in the
  `tool_call` event). The client sends an assistant message back as it
  received it: the joined `text` pieces as `content`, the joined
  `reasoning` pieces as `reasoning`, the calls in order.
- A tool message answers one call, named by `tool_call_id`.
- A system message, if there is one, comes first.

A tool:

```json
{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}
```

`parameters` is a JSON Schema object; without it the tool takes no
arguments.

## 5. Sessions and the cache

A session is a name for a KV cache in the child. The client holds the
conversation and sends all of it with each `generate`; the child renders
it to a prompt, compares the prompt's tokens with those the session's
cache holds, keeps the longest common beginning and runs only the rest.
So:

- a turn that continues a conversation costs its new tokens only, and
  `cached_tokens` says how much was reused;
- nothing breaks when the child has lost a cache (it was restarted, or
  the cache was taken for the memory budget): the next turn runs the
  whole prompt, and `cached_tokens` is 0;
- one session has one unfinished `generate` at a time; a second one for
  the same session is an `error` of kind `invalid_request`.

The caches of all sessions share the budget of `--memory-gb`. When they
exceed it, sessions that are not generating lose their caches, the least
recently used first. A session that is generating keeps its own, so one
long conversation may exceed the budget alone.

## 6. Errors

```json
{"id":"7","event":"error","kind":"not_found","message":"model `Qwen/Qwen3-9B` is not in the cache"}
```

| `kind` | When |
|---|---|
| `invalid_request` | A member is missing or of the wrong type, the `op` is unknown, the id is in use, the prompt is longer than the context, an option is out of range, a session is busy. |
| `not_found` | The model is not in the cache directory. |
| `backend_error` | Everything else: the model did not load, the GPU failed. `message` says what happened. |

A line that is not a JSON object, or has no `id`, is answered with an
`error` of kind `invalid_request` and `"id":null`. No error ends the
child or disturbs other requests. After an `error` on a `generate` with
a session, the session's cache may be gone (section 5 applies).

## 7. The command

```
lllm serve [--connect PATH] [--device auto|metal|cpu] [--memory-gb N]
           [--max-context N] [--models-dir DIR]
lllm models [--json] [--models-dir DIR] [--max-context N]
lllm --version
```

- `serve` speaks the protocol above, on its standard input and output,
  or with `--connect PATH` on the socket at `PATH` (section 9).
  `--device auto` (the default) takes
  the GPU when it works and the CPU otherwise; `--memory-gb` (default 8)
  is the budget of section 5; `--max-context` limits prompt plus answer
  below the model's own limit; `--models-dir` is a Hugging Face cache
  directory (default: the user's).
- `models` lists the models without starting the GPU. With `--json` it
  prints one line, `{"models":[{"name":"Qwen/Qwen3-4B","context_window":40960}]}`;
  without, one name per line.
- `--version` prints `lllm 0.1.0`.
- `models` and `--version` do not load Metal.jl and answer in about a
  second. Exit code 0 on success, 2 for a wrong command line (with a
  message on standard error), 1 for any other failure.

## 8. An example

Client lines are marked `>`, child lines `<`.

```
< {"event":"ready","protocol":1,"version":"0.1.0","device":"metal"}
> {"id":"a1","op":"generate","session":"ses_1","model":"Qwen/Qwen3-4B","messages":[{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Read notes.txt and tell me the password."}],"tools":[{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]}
< {"id":"a1","event":"start","prompt_tokens":182}
< {"id":"a1","event":"reasoning","text":"I should read the file."}
< {"id":"a1","event":"tool_call","call_id":"call_01","name":"read","arguments":"{\"path\":\"notes.txt\"}"}
< {"id":"a1","event":"end","finish":"tool_calls","usage":{"prompt_tokens":182,"cached_tokens":0,"output_tokens":29}}
> {"id":"a2","op":"generate","session":"ses_1","model":"Qwen/Qwen3-4B","messages":[{"role":"system","content":"You are a coding agent."},{"role":"user","content":"Read notes.txt and tell me the password."},{"role":"assistant","content":"","reasoning":"I should read the file.","tool_calls":[{"id":"call_01","name":"read","arguments":"{\"path\":\"notes.txt\"}"}]},{"role":"tool","tool_call_id":"call_01","content":"The password of the day is marzipan-42."}],"tools":[{"name":"read","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]}
< {"id":"a2","event":"start","prompt_tokens":231}
< {"id":"a2","event":"text","text":"The password is "}
< {"id":"a2","event":"text","text":"marzipan-42."}
< {"id":"a2","event":"end","finish":"stop","usage":{"prompt_tokens":231,"cached_tokens":176,"output_tokens":9}}
> {"id":"a3","op":"release","session":"ses_1"}
< {"id":"a3","event":"result"}
> {"id":"a4","op":"shutdown"}
< {"id":"a4","event":"result"}
```

(The token counts are made up.)

## 9. Connecting to a running client

With `lllm serve --connect PATH` the user (or a process manager) starts
`lllm`, not the client. The client listens on a Unix domain socket at
`PATH`; `lllm` connects to it, writes its `ready` line, and from then on
the connection carries the protocol of sections 1 to 6, the client
asking and `lllm` answering. Standard input is not read, and standard
output is not part of the protocol.

What `lllm` does:

- While nobody listens at `PATH` (no such file, or the connection is
  refused) it tries again every second, and says so once on standard
  error. It can be started before the client.
- When the connection ends without a `shutdown` request, it stops every
  generation, frees the caches of all sessions, keeps its models loaded,
  and connects again as above. A client that is restarted finds the
  models still loaded.
- A `shutdown` request ends the process, as in section 2. So does an
  interrupt or a termination signal, which the client sees as the end of
  the connection.

What the client does:

- The socket lies in a directory that only the user can enter (mode
  0700) and has mode 0600. Nothing else authenticates a connection, so
  the client never listens for `lllm` on a network address.
- It accepts connections at any time. A connection counts when its
  `ready` line has arrived with a protocol number the client knows; one
  that sends something else, or nothing for 10 s, is sent `shutdown`
  and closed.
- The newest connection that counts is the current one: every new
  request goes to it. The `lllm` that was current before, whether it had
  connected or was a child the client started, gets no new `generate`;
  when its unfinished requests have ended the client sends it `shutdown`
  (and reaps it, if it was a child). So starting a new `lllm` replaces
  the running one without breaking a stream.
- When the current connection ends, the unfinished streams on it end
  with an error, as for a child that died. The client then has no
  `lllm` until one connects, or it starts a child, as it is configured.
- A client that stops closes its connections without `shutdown`, so
  that `lllm` waits for the next client.
- The caches do not move from one `lllm` to the next: the first turn of
  a session on a new one runs the whole prompt (section 5).

```
$ lllm serve --connect ~/.local/state/sllm/local/lllm.sock
lllm: nobody listens at ~/.local/state/sllm/local/lllm.sock; trying again every second
lllm: connected
```
