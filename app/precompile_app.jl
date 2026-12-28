# Run by PackageCompiler while it builds the application: `lLLM.main` is
# driven as a client would drive it, so that what the command runs is
# compiled into the image. No downloaded model and no network: the models
# are made here (fixture.jl) and thrown away.
#
# The CPU part always runs. The GPU part runs when Metal.functional() and
# must not fail the build: a runner's paravirtual device may fail it.
# `LLLM_PRECOMPILE_GPU=0` leaves it out. What was covered is printed as
# "precompile: ...".

using lLLM
using lLLM: JSON
using Metal
using lLLMApp

include(joinpath(@__DIR__, "fixture.jl"))

const ROOT    = dirname(@__DIR__)
const TOKENS  = joinpath(ROOT, "test", "fixtures", "tiny-tokenizer")
const SCRATCH = mktempdir()

note(what) = println("precompile: ", what)

mutable struct Client
    input::Base.Pipe
    output::Base.Pipe
    server::Task
    lines::Vector{Any}
    reader::Task
end

function pipe()
    p = Base.Pipe()
    Base.link_pipe!(
        p; reader_supports_async = true, writer_supports_async = true
    )
    return p
end

# `lLLM.main(["serve", args...])` on two pipes
function start_serve(args...; kwargs...)
    requests = pipe()
    answers  = pipe()
    server = @async try
        lLLM.main(
            ["serve", args...];
            input = requests.out, output = answers.in, kwargs...
        )
    finally
        close(answers.in)
    end
    lines  = Any[]
    reader = @async for line in eachline(answers.out)
        push!(lines, JSON.parse(line))
    end
    return Client(requests, answers, server, lines, reader)
end

function wait_for(f, c::Client; timeout = 300.0)
    t0 = time()
    while time() - t0 < timeout
        i = findfirst(f, c.lines)
        i === nothing || return c.lines[i]
        sleep(0.005)
    end
    error("precompile: timeout; lines so far: $(c.lines)")
end

function send(c::Client, obj)
    write(c.input, JSON.json(obj) * "\n")
    return nothing
end

terminal(l) = l["event"] in ("result", "end", "error")
ready(c) = wait_for(l -> get(l, "event", "") == "ready", c)

function ask(c::Client, obj; timeout = 300.0)
    send(c, obj)
    id = obj["id"]
    wait_for(l -> get(l, "id", nothing) == id && terminal(l), c; timeout)
    return [l for l in c.lines if get(l, "id", nothing) == id]
end

function stop!(c::Client)
    ask(c, Dict("id" => "shutdown", "op" => "shutdown"))
    wait(c.server)
    wait(c.reader)
    return nothing
end

user(text) = Dict("role" => "user", "content" => text)

function generate(id, model, messages; kwargs...)
    o = Dict{String, Any}(
        "id" => id, "op" => "generate", "model" => model,
        "messages" => messages, "temperature" => 0
    )
    for (k, v) in kwargs
        o[String(k)] = v
    end
    return o
end

#______________________________________________________________________________
# A model that says what the script says: the real forward pass, with the
# logits replaced, so that reasoning and tool calls can be driven without
# trained weights.
#

mutable struct Scripted
    inner::Any
    config::ModelConfig
    script::Vector{Int32}
    step::Int
end

function Scripted(dir)
    inner = load_model(dir)
    return Scripted(inner, inner.config, Int32[], 0)
end

lLLM.KVCache(m::Scripted; capacity = 4096) = KVCache(m.inner; capacity)

function lLLM.forward!(m::Scripted, cache, tokens; kwargs...)
    logits = forward!(m.inner, cache, tokens; kwargs...)
    length(tokens) == 1 || (m.step = 0)
    m.step += 1
    forced = fill(-1f4, length(logits))
    forced[m.script[min(m.step, length(m.script))] + 1] = 0
    return forced
end

#______________________________________________________________________________
# The CPU
#

function cpu_part()
    tokenizer = load_tokenizer(TOKENS)
    dir       = write_model(joinpath(SCRATCH, "tiny"); tokenizer = TOKENS)
    empty     = mkpath(joinpath(SCRATCH, "empty"))

    lLLMApp.command(["--version"])
    lLLMApp.command(["models", "--json", "--models-dir", empty])
    buf = IOBuffer()
    lLLM.main(["models", "--models-dir", empty]; output = buf)
    lLLM.main(["--help"]; output = buf)
    note("--version, models, help")

    c = start_serve("--device", "cpu", "--models-dir", empty)
    ready(c)
    ask(c, Dict("id" => "m", "op" => "models"))
    ask(c, generate(
        "t1", dir, [user("Hello")];
        thinking = false, max_tokens = 8, session = "s"
    ))
    ask(c, generate(
        "t2", dir, [
            user("Hello"), Dict("role" => "assistant", "content" => "Hi"),
            user("Again")
        ];
        max_tokens = 8, session = "s", seed = 1, temperature = 0.7, top_p = 0.9
    ))
    ask(c, Dict("id" => "st", "op" => "status"))
    send(c, generate("long", dir, [user("Count.")]; max_tokens = 200))
    wait_for(l -> get(l, "id", nothing) == "long" && l["event"] == "start", c)
    ask(c, Dict("id" => "cn", "op" => "cancel", "target" => "long"))
    wait_for(l -> get(l, "id", nothing) == "long" && terminal(l), c)
    ask(c, generate("nf", "no/such-model", [user("Hi")]))
    ask(c, Dict("id" => "rl", "op" => "release", "session" => "s"))
    stop!(c)
    note("serve on a model directory: text, status, cancel, release, shutdown")

    # a quantized model, made by the command and read by the CPU
    qdir = joinpath(SCRATCH, "tiny-q5")
    code = lLLM.main(
        ["quantize", dir, "--group", "32", "--dest", qdir];
        output = IOBuffer()
    )
    code == 0 || error("precompile: lllm quantize failed")
    c = start_serve("--device", "cpu", "--models-dir", empty)
    ready(c)
    ask(c, generate(
        "q1", qdir, [user("Hello")]; thinking = false, max_tokens = 8
    ))
    stop!(c)
    note("quantize, and serve on the quantized model")

    model  = Scripted(dir)
    loader = (native, device) -> (model, tokenizer)
    c = start_serve("--device", "cpu"; loader)
    ready(c)
    tools = [Dict(
        "name"        => "get_weather",
        "description" => "Weather of a city",
        "parameters"  => Dict(
            "type"       => "object",
            "properties" => Dict("city" => Dict("type" => "string")),
            "required"   => ["city"]
        )
    )]
    model.script = encode(
        tokenizer, "<think>\nI think.\n</think>\n\nHello.<|im_end|>"
    )
    lines = ask(c, generate(
        "r1", "scripted", [user("Hi")]; max_tokens = 64, session = "x"
    ))
    any(l -> l["event"] == "reasoning", lines) ||
        error("precompile: the scripted reasoning was not seen")
    model.script = encode(
        tokenizer,
        "<tool_call>\n{\"name\": \"get_weather\", " *
        "\"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>"
    )
    lines = ask(c, generate(
        "c1", "scripted", [user("Weather in Paris?")];
        tools, thinking = false, max_tokens = 64, session = "y"
    ))
    call = findfirst(l -> l["event"] == "tool_call", lines)
    call === nothing && error("precompile: the scripted call was not seen")
    id = lines[call]["call_id"]
    model.script = encode(tokenizer, "It is sunny.<|im_end|>")
    ask(c, generate(
        "c2", "scripted", [
            user("Weather in Paris?"),
            Dict(
                "role" => "assistant", "content" => "",
                "tool_calls" => [Dict(
                    "id" => id, "name" => "get_weather",
                    "arguments" => "{\"city\": \"Paris\"}"
                )]
            ),
            Dict("role" => "tool", "tool_call_id" => id, "content" => "Sunny")
        ];
        tools, thinking = false, max_tokens = 64, session = "y"
    ))
    stop!(c)
    note("serve with scripted reasoning, a tool call and its continuation")
end

#______________________________________________________________________________
# The GPU
#

# The kernels are specialised on the head dimension and on the number of
# query heads per key-value head: Qwen3-0.6B has 16 heads over 8, the 4B
# has 32 over 8, both head dimension 128, bfloat16.
const SHAPES = ((16, 8), (32, 8))

function long_prompt(tokenizer, n)
    text = ""
    while length(encode(tokenizer, text)) < n
        text *= "the quick brown fox jumps over the lazy dog and then rests. "
    end
    return text
end

function gpu_part()
    if get(ENV, "LLLM_PRECOMPILE_GPU", "1") == "0"
        return note("LLLM_PRECOMPILE_GPU=0: GPU part skipped")
    end
    Metal.functional() || return note("no working GPU: GPU part skipped")
    tokenizer = load_tokenizer(TOKENS)
    long      = long_prompt(tokenizer, 1100)
    for (heads, kv) in SHAPES
        dir = write_model(
            joinpath(SCRATCH, "gpu-$heads-$kv");
            tokenizer = TOKENS, dtype = :bf16, hidden = 512, heads,
            kv_heads = kv, head_dim = 128, inter = 512, layers = 2,
            max_positions = 2048
        )
        c = start_serve(
            "--device", "metal", "--models-dir", SCRATCH;
            gpu_bytes = () -> Int(Metal.device().currentAllocatedSize)
        )
        ready(c)
        ask(c, generate(
            "s", dir, [user("Hello")]; thinking = false, max_tokens = 6
        ))
        lines = ask(c, generate(
            "l", dir, [user(long)]; thinking = false, max_tokens = 6
        ))
        ask(c, Dict("id" => "st", "op" => "status"))
        stop!(c)
        for bits in (4, 5, 6, 8)
            qdir = quantize_model(
                dir; bits, group = 64, dest = joinpath(SCRATCH, "q$bits-$heads")
            )
            c = start_serve(
                "--device", "metal", "--models-dir", SCRATCH;
                gpu_bytes = () -> Int(Metal.device().currentAllocatedSize)
            )
            ready(c)
            ask(c, generate(
                "qs", qdir, [user("Hello")]; thinking = false, max_tokens = 6
            ))
            ask(c, generate(
                "ql", qdir, [user(long)]; thinking = false, max_tokens = 6
            ))
            stop!(c)
        end
        note(
            "GPU, $heads heads over $kv: prompts of " *
            "$(lines[1]["prompt_tokens"]) tokens and a short one, decode"
        )
    end
end

# lLLMMetalExt keeps the kernels it has launched in `KERNELS`, with the
# pipeline objects of this process; those must not go into the image.
function forget_kernels()
    ext = Base.get_extension(lLLM, :lLLMMetalExt)
    ext === nothing && error("precompile: lLLMMetalExt is not loaded")
    for ((f, types), _) in ext.KERNELS
        vals = [string(t)[5:end - 1] for t in types.parameters if t <: Val]
        note("kernel $f $(join(vals, " "))")
    end
    empty!(ext.KERNELS)
    return nothing
end

try
    cpu_part()
    try
        gpu_part()
    catch err
        note("GPU part failed, the image is built without it:")
        showerror(stdout, err)
        println()
    end
    forget_kernels()
finally
    rm(SCRATCH; recursive = true, force = true)
end
