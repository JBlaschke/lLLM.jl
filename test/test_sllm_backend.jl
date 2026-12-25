# The `local` backend of sLLM (ext/lLLMsLLMExt, docs/architecture.md section
# 16): options, sessions, events, usage, cache reuse, tools, limits,
# interrupt, close, the memory budget and errors, on stand-in models.

Base.include(@__MODULE__, joinpath(@__DIR__, "env_sllm", "helpers.jl"))

function refused(f)
    try
        f()
    catch e
        return e isa S.SLLMError ? e.kind : :other
    end
    return :accepted
end

# One turn through a fresh session on a fresh backend.
function one_turn(text, reply; kwargs...)
    model = Scripted()
    turn!(model, reply)
    b, _ = local_backend("scripted" => model; kwargs...)
    s = S.open_session(b, spec())
    return ask!(s, text), s, b, model
end

@testset "registration and options" begin
    @test S.BACKEND_CONSTRUCTORS["local"] === Ext.LocalBackend
    @test "local" in S.COMMANDLESS_BACKENDS

    b = Ext.LocalBackend(S.BackendConfig())
    @test S.backend_name(b) == "local"
    @test b.device == "auto"
    @test b.models_dir === nothing
    @test b.max_context === nothing
    @test b.memory_bytes == 8 * 1024^3

    options = Dict{String,Any}(
        "device" => "cpu", "models_dir" => "/nowhere", "memory_gb" => 2,
        "max_context" => 500
    )
    b = Ext.LocalBackend(S.BackendConfig(options = options))
    @test (b.device, b.models_dir, b.max_context) == ("cpu", "/nowhere", 500)
    @test b.memory_bytes == 2 * 1024^3

    bad(opts) = try
        Ext.LocalBackend(S.BackendConfig(options = Dict{String,Any}(opts)))
        ""
    catch e
        e isa ArgumentError ? e.msg : "other"
    end
    @test occursin("`colour`", bad("colour" => "red"))
    @test occursin("`device`", bad("device" => "gpu"))
    @test occursin("`device`", bad("device" => 3))
    @test occursin("`memory_gb`", bad("memory_gb" => 0))
    @test occursin("`memory_gb`", bad("memory_gb" => "lots"))
    @test occursin("`max_context`", bad("max_context" => 0))
    @test occursin("`max_context`", bad("max_context" => 1.5))
    @test occursin("`models_dir`", bad("models_dir" => 3))
end

@testset "a text turn" begin
    events, s, b, model = one_turn("Hi there", "Hello, friend.")
    @test events[1] isa S.MessageStart
    @test events[1].model == "scripted"
    @test startswith(events[1].id, "msg_")
    @test text_of(events) == "Hello, friend."
    @test all(e -> e isa Union{S.MessageStart,S.TextDelta,S.MessageEnd}, events)
    last = final_of(events)
    @test last isa S.MessageEnd
    @test last.stop_reason == :end_turn

    # usage is exact: the prompt is split into what was cached and what was
    # not, and the output is the generated tokens without the end token
    prompt = length(s.ctx.tokens) - last.usage.output_tokens - 1
    @test last.usage.output_tokens == length(encode(tok, "Hello, friend."))
    @test last.usage.cache_read_tokens == 0
    @test last.usage.input_tokens == prompt
    @test last.usage.cache_write_tokens == 0
    @test last.usage.reasoning_tokens == 0
    @test model.first == [(0, prompt)]
    @test S.status(s) == :idle
    @test isempty(S.pending_tool_calls(s))
    @test S.fold_events(events).stop_reason == :end_turn

    prompt_text = held(s)
    @test startswith(prompt_text, "<|im_start|>user\nHi there<|im_end|>\n")
    @test occursin("<|im_start|>assistant\nHello, friend.<|im_end|>", prompt_text)
    close(s)
    @test S.status(s) == :closed
end

@testset "later turns reuse the cache" begin
    model = Scripted()
    b, loads = local_backend("scripted" => model)
    s = S.open_session(b, spec(system = "Be brief."))
    turn!(model, "One.")
    first = ask!(s, "first")
    held1 = copy(s.ctx.tokens)

    turn!(model, "Two.")
    second = ask!(s, "second")
    u = final_of(second).usage
    @test text_of(second) == "Two."
    # everything the first turn left in the cache is a prefix of the new prompt
    @test u.cache_read_tokens == length(held1)
    @test model.first[2][1] == length(held1)
    @test u.input_tokens + u.cache_read_tokens ==
        length(s.ctx.tokens) - u.output_tokens - 1
    @test startswith(held(s), "<|im_start|>system\nBe brief.<|im_end|>\n")
    @test length(loads) == 1                        # one load for both turns
    @test count("<|im_start|>user", held(s)) == 2
end

@testset "a session seeded with history" begin
    history = S.Message[
        S.Message(:user, [S.TextPart("What is 1+1?")]),
        S.Message(:assistant, [S.TextPart("2")]),
    ]
    events, s, _, _ = let
        model = Scripted()
        turn!(model, "3")
        b, _ = local_backend("scripted" => model)
        s = S.open_session(b, spec(history = history))
        ask!(s, "And 2+1?"), s, b, model
    end
    text = held(s)
    @test occursin("<|im_start|>user\nWhat is 1+1?<|im_end|>", text)
    @test occursin("<|im_start|>assistant\n2<|im_end|>", text)
    @test occursin("<|im_start|>user\nAnd 2+1?<|im_end|>", text)
    @test text_of(events) == "3"
end

@testset "reasoning and text" begin
    reply = "<think>\nplan it\n</think>\n\nThe answer."
    events, s, _, _ = one_turn("q", reply)
    kinds = [typeof(e) for e in events]
    @test reasoning_of(events) == "plan it"
    @test text_of(events) == "The answer."
    @test of_type(events, S.ReasoningEnd) == [S.ReasoningEnd("")]
    i_end = findfirst(e -> e isa S.ReasoningEnd, events)
    i_txt = findfirst(e -> e isa S.TextDelta, events)
    @test i_end < i_txt
    @test all(i -> events[i] isa S.ReasoningDelta, 2:i_end-1)
    r = S.fold_events(events)
    @test r.message.parts[1] isa S.ReasoningPart
    @test S.text(r) == "The answer."
    # the reasoning is kept in the conversation
    @test s.messages[end].reasoning == "plan it"
    @test s.messages[end].content == "The answer."
end

@testset "tool calls" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    tools = [S.ToolSpec(
        "get_weather", "Weather of a city",
        S.parse_json("""{"type": "object", "properties": {"city": {"type": "string"}}}""")
    )]
    s = S.open_session(b, spec(tools = tools))
    args = """{"city": "Paris"}"""
    turn!(model, "Let me check.\n" * call_text("get_weather", args))
    events = ask!(s, "Weather in Paris?")
    @test occursin("<tools>", held(s))
    @test occursin("\"name\": \"get_weather\"", held(s))
    @test text_of(events) == "Let me check."
    starts = of_type(events, S.ToolCallStart)
    @test length(starts) == 1
    @test starts[1].index == 0
    @test starts[1].name == "get_weather"
    @test startswith(starts[1].id, "call_")
    frags = [e.fragment for e in of_type(events, S.ToolCallDelta)]
    @test S.parse_json(join(frags)) == S.parse_json(args)
    @test of_type(events, S.ToolCallEnd) == [S.ToolCallEnd(0)]
    @test final_of(events).stop_reason == :tool_use
    @test S.status(s) == :awaiting_tools
    pending = S.pending_tool_calls(s)
    @test [c.name for c in pending] == ["get_weather"]
    @test pending[1].id == starts[1].id
    @test S.parse_json(pending[1].arguments) == S.parse_json(args)
    @test S.tool_calls(S.fold_events(events)) == pending

    # every pending call must be answered, and nothing else
    id = pending[1].id
    @test refused(() -> S.send!(s, words("never mind"))) == :invalid_request
    @test refused(
        () -> S.send!(s, [S.ToolResultPart("call_other", [S.TextPart("x")], false)])
    ) == :invalid_request
    @test refused(() -> S.send!(s, [
        S.ToolResultPart(id, [S.TextPart("x")], false), S.TextPart("and also")
    ])) == :invalid_request
    @test S.status(s) == :awaiting_tools

    turn!(model, "Sunny, 21 degrees.")
    result = S.ToolResultPart(id, [S.TextPart("sunny, 21C")], false)
    events2 = drain(S.send!(s, [result]))
    @test text_of(events2) == "Sunny, 21 degrees."
    @test final_of(events2).stop_reason == :end_turn
    @test S.status(s) == :idle
    @test occursin("<tool_response>\nsunny, 21C\n</tool_response>", held(s))
    @test final_of(events2).usage.cache_read_tokens > 0

    # no pending call: results are refused
    @test refused(() -> S.send!(s, [result])) == :invalid_request

    # two calls in one message, an error result
    turn!(model, call_text("get_weather", "{}") * "\n" *
        call_text("get_weather", """{"city": "Rome"}"""))
    events3 = ask!(s, "and Rome and nowhere?")
    @test [e.index for e in of_type(events3, S.ToolCallStart)] == [0, 1]
    @test final_of(events3).stop_reason == :tool_use
    ids = [c.id for c in S.pending_tool_calls(s)]
    @test length(unique(ids)) == 2
    turn!(model, "Done.")
    drain(S.send!(s, [
        S.ToolResultPart(ids[1], [S.TextPart("boom")], true),
        S.ToolResultPart(ids[2], [S.TextPart("fine")], false),
    ]))
    @test occursin("Error: boom", held(s))
    close(s)
end

@testset "tool_choice none withholds the tools" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    tools = [S.ToolSpec("f", "", nothing)]
    s = S.open_session(b, spec(tools = tools))
    turn!(model, "ok")
    ask!(s, "hi"; options = S.TurnOptions(tool_choice = S.ToolChoice(:none, "")))
    @test !occursin("<tools>", held(s))
    s2 = S.open_session(b, spec(tools = tools))
    turn!(model, "ok")
    ask!(s2, "hi")
    @test occursin("<tools>", held(s2))
    @test occursin("\"parameters\": {\"type\": \"object\"", held(s2))
end

@testset "effort and thinking" begin
    function prompt_of(sp)
        model = Scripted()
        turn!(model, "ok")
        b, _ = local_backend("scripted" => model)
        s = S.open_session(b, sp)
        ask!(s, "hi")
        return held(s)
    end
    off = "<|im_start|>assistant\n<think>\n\n</think>\n\nok"
    on  = "<|im_start|>assistant\nok"
    @test occursin(on, prompt_of(spec()))
    @test occursin(off, prompt_of(spec(effort = :minimal)))
    for effort in (:low, :medium, :high, :xhigh, :max)
        @test occursin(on, prompt_of(spec(; effort)))
    end
    no_think = Dict{String,Any}("thinking" => false)
    @test occursin(off, prompt_of(spec(options = no_think)))
    @test occursin(on, prompt_of(spec(options = no_think, effort = :high)))
    @test occursin(
        off, prompt_of(spec(options = Dict{String,Any}("thinking" => true), effort = :minimal))
    )
    b, _ = local_backend("scripted" => Scripted())
    bad = spec(options = Dict{String,Any}("thinking" => "yes"))
    @test refused(() -> S.open_session(b, bad)) == :invalid_request
end

@testset "stop sequences and token limits" begin
    events, s, _, _ = one_turn("go", "abcENDdef"; )
    @test final_of(events).stop_reason == :end_turn

    model = Scripted()
    turn!(model, "abcENDdef")
    b, _ = local_backend("scripted" => model)
    s = S.open_session(b, spec())
    events = ask!(s, "go"; options = S.TurnOptions(stop = ["END"]))
    @test text_of(events) == "abc"
    @test final_of(events).stop_reason == :stop_sequence
    @test s.messages[end].content == "abc"

    turn!(model, "0123456789"; eos = false)
    s = S.open_session(b, spec())
    events = ask!(s, "go"; options = S.TurnOptions(max_output_tokens = 4))
    @test length(encode(tok, text_of(events))) == 4
    @test text_of(events) == "0123"
    @test final_of(events).stop_reason == :max_tokens
    @test final_of(events).usage.output_tokens == 4
    @test S.status(s) == :idle

    # a limit of 1 gives one token
    turn!(model, "xyz"; eos = false)
    events = ask!(s, "again"; options = S.TurnOptions(max_output_tokens = 1))
    @test text_of(events) == "x"
end

@testset "the context limit" begin
    model = Scripted()
    turn!(model, "0123456789"; eos = false)
    b, _ = local_backend("scripted" => model; max_context = 40)
    s = S.open_session(b, spec())
    events = ask!(s, "go")
    prompt = final_of(events).usage.input_tokens
    # the reply stops where the context is full
    @test prompt + final_of(events).usage.output_tokens == 40
    @test final_of(events).stop_reason == :max_tokens

    long = S.open_session(b, spec())
    events = ask!(long, repeat("word ", 100))
    @test length(events) == 2
    @test events[1] isa S.MessageStart
    err = events[2]
    @test err isa S.StreamError
    @test err.error.kind == :invalid_request
    @test occursin("limit is 40", err.error.message)
    @test !occursin("word", err.error.message)
    @test S.status(long) == :closed

    # the model's own limit applies when it is lower
    small = Scripted(max_positions = 30)
    turn!(small, "0123456789"; eos = false)
    b2, _ = local_backend("scripted" => small; max_context = 1000)
    s2 = S.open_session(b2, spec())
    e2 = ask!(s2, "go")
    @test final_of(e2).usage.input_tokens + final_of(e2).usage.output_tokens == 30
    infos = Ext.LocalBackend(; loader = nothing, max_context = 10)
    @test Ext._local_limit(
        infos, Ext.LocalLoaded(nothing, nothing, :qwen3, 50)
    ) == 10
    @test Ext._local_limit(
        Ext.LocalBackend(), Ext.LocalLoaded(nothing, nothing, :qwen3, 50)
    ) == 50
end

@testset "sampling options" begin
    folded = Folded(tiny)
    b, _ = local_backend("folded" => folded)
    function run(; kwargs...)
        s = S.open_session(b, spec("folded"; effort = :minimal))
        options = S.TurnOptions(; max_output_tokens = 12, kwargs...)
        events = ask!(s, "hello"; options)
        return text_of(events), s.ctx.tokens[end-12:end-1]
    end
    greedy1 = run(temperature = 0.0)
    greedy2 = run(temperature = 0.0)
    @test greedy1 == greedy2
    @test run() == greedy1             # the model's own default is greedy

    again = run(temperature = 1000.0, seed = 7)
    @test run(temperature = 1000.0, seed = 7) == again
    @test run(temperature = 1000.0, top_p = 0.9, seed = 7) ==
        run(temperature = 1000.0, top_p = 0.9, seed = 7)
    others = [run(temperature = 1000.0, seed = k)[2] for k in 8:12]
    @test any(t -> t != again[2], others)
    @test any(t -> t != greedy1[2], others)

    s = S.open_session(b, spec("folded"))
    for bad in (
                S.TurnOptions(temperature = -1.0),
                S.TurnOptions(top_p = 0.0),
                S.TurnOptions(top_p = 1.5),
                S.TurnOptions(stop = [""]),
                S.TurnOptions(max_output_tokens = 0),
            )
        @test refused(() -> S.send!(s, words("x"); options = bad)) ==
            :invalid_request
    end
    @test S.status(s) == :idle
end

@testset "interrupt" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    s = S.open_session(b, spec())
    reached = Channel{Int}(1)
    model.hook = step -> begin
        if step == 5
            put!(reached, step)
            timedwait(() -> s.interrupted, 10.0)
        end
    end
    turn!(model, "abcdefghijklmnopqrstuvwxyz"; eos = false)
    ch = S.send!(s, words("go"))
    take!(reached)
    @test S.status(s) == :running
    stopper = @async S.interrupt!(s)
    events = drain(ch)
    wait(stopper)
    @test events[1] isa S.MessageStart
    @test final_of(events) == S.MessageEnd(:interrupted, S.Usage())
    @test 0 < length(text_of(events)) < 26
    @test S.status(s) == :idle
    seen = text_of(events)

    # the session goes on; what was said is part of the conversation
    model.hook = nothing
    turn!(model, "again")
    events2 = ask!(s, "continue")
    @test text_of(events2) == "again"
    @test occursin("<|im_start|>assistant\n$seen", held(s))
    @test final_of(events2).usage.cache_read_tokens > 0

    # interrupt with nothing running does nothing
    @test S.interrupt!(s) === nothing

    # waiting for the generation slot is interruptible
    turn!(model, "never")
    s2 = S.open_session(b, spec())
    lock(b.gen_lock) do
        ch2 = S.send!(s2, words("hi"))
        sleep(0.05)
        @test !isready(ch2)
        S.interrupt!(s2)
        e2 = drain(ch2)
        @test e2[1] isa S.MessageStart
        @test final_of(e2) == S.MessageEnd(:interrupted, S.Usage())
    end
    @test S.status(s2) == :idle
end

@testset "one generation at a time" begin
    a, c = Scripted(), Scripted()
    b, _ = local_backend("a" => a, "c" => c)
    sa = S.open_session(b, spec("a"))
    sc = S.open_session(b, spec("c"))
    reached = Channel{Int}(1)
    release = Ref(false)
    a.hook = step -> begin
        if step == 2
            put!(reached, step)
            timedwait(() -> release[], 10.0)
        end
    end
    turn!(a, "from a")
    turn!(c, "from c")
    cha = S.send!(sa, words("hi"))
    take!(reached)
    chc = S.send!(sc, words("hi"))
    sleep(0.1)
    @test !isready(chc)                         # waits behind a
    @test S.status(sc) == :running
    release[] = true
    ea = drain(cha)
    ec = drain(chc)
    @test text_of(ea) == "from a"
    @test text_of(ec) == "from c"
    @test S.status(sa) == S.status(sc) == :idle
end

@testset "close and shutdown" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    s = S.open_session(b, spec())
    reached = Channel{Int}(1)
    model.hook = step -> begin
        if step == 3
            put!(reached, step)
            timedwait(() -> s.closing, 10.0)
        end
    end
    turn!(model, "abcdefghijklmnop"; eos = false)
    ch = S.send!(s, words("go"))
    take!(reached)
    closer = @async close(s)
    events = drain(ch)
    wait(closer)
    err = final_of(events)
    @test err isa S.StreamError
    @test err.error.kind == :backend_error
    @test S.status(s) == :closed
    @test s.ctx === nothing
    close(s)                                    # idempotent
    @test refused(() -> S.send!(s, words("x"))) == :invalid_request
    @test isempty(b.sessions)

    s1 = S.open_session(b, spec())
    s2 = S.open_session(b, spec())
    S.shutdown!(b)
    S.shutdown!(b)
    @test S.status(s1) == S.status(s2) == :closed
    @test isempty(b.models)
    @test refused(() -> S.open_session(b, spec())) == :backend_unavailable
    @test !S.check(b).available
end

@testset "the memory budget" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    sessions = [S.open_session(b, spec()) for _ in 1:3]
    function turn(s, reply)
        turn!(model, reply)
        return ask!(s, "talk")
    end
    turn(sessions[1], "one")
    one = Ext._local_cache_bytes(sessions[1].ctx)
    @test one > 0
    b.memory_bytes = 2one + 1

    turn(sessions[2], "two")
    @test all(s -> s.ctx !== nothing, sessions[1:2])
    oldest = sessions[1].ctx
    turn(sessions[3], "three")
    # the least recently used one lost its cache, the others kept theirs
    @test sessions[1].ctx === nothing
    @test isempty(oldest.cache.k)                   # released, not only dropped
    @test sessions[2].ctx !== nothing && sessions[3].ctx !== nothing
    @test S.status(sessions[1]) == :idle

    # its next turn prefills the whole conversation again
    events = turn(sessions[1], "uno")
    @test text_of(events) == "uno"
    @test final_of(events).usage.cache_read_tokens == 0
    @test model.first[end][1] == 0
    @test sessions[1].ctx !== nothing
    @test sessions[2].ctx === nothing               # now the oldest

    # a session that is waiting for tool results is dropped too
    tools = [S.ToolSpec("f", "", nothing)]
    waiting = S.open_session(b, spec(tools = tools))
    turn(waiting, call_text("f", "{}"))
    @test S.status(waiting) == :awaiting_tools
    b.memory_bytes = 1
    turn(sessions[3], "x")
    @test waiting.ctx === nothing
    @test S.status(waiting) == :awaiting_tools
    id = S.pending_tool_calls(waiting)[1].id
    turn!(model, "after the tool")
    events = drain(S.send!(waiting, [S.ToolResultPart(id, [S.TextPart("r")], false)]))
    @test text_of(events) == "after the tool"
    @test final_of(events).usage.cache_read_tokens == 0

    # a running session keeps its cache, even over the budget
    @test b.memory_bytes == 1
    @test text_of(turn(sessions[3], "still works")) == "still works"

    # closing a session releases its cache
    b.memory_bytes = 2one + 1
    turn(sessions[3], "once more")
    kept = sessions[3].ctx
    @test !isempty(kept.cache.k)
    close(sessions[3])
    @test sessions[3].ctx === nothing
    @test isempty(kept.cache.k)
end

@testset "errors" begin
    model = Scripted()
    b, _ = local_backend("scripted" => model)
    s = S.open_session(b, spec())

    # images, agent mode, empty input
    image = S.ImagePart("image/png", "AAAA", "")
    @test refused(() -> S.send!(s, [S.TextPart("look"), image])) ==
        :invalid_request
    @test refused(() -> S.send!(s, S.ContentPart[])) == :invalid_request
    @test refused(() -> S.open_session(b, spec(mode = :agent))) ==
        :invalid_request
    with_image = S.Message[S.Message(:user, [image])]
    @test refused(() -> S.open_session(b, spec(history = with_image))) ==
        :invalid_request
    @test S.status(s) == :idle

    # an unknown model is a stream error before anything else
    ghost = S.open_session(b, spec("ghost"))
    events = ask!(ghost, "hi")
    @test length(events) == 2
    @test events[2] isa S.StreamError
    @test events[2].error.kind == :not_found
    @test S.status(ghost) == :closed

    # the default loader: a name that is not in the cache
    dir = mktempdir()
    plain = Ext.LocalBackend(models_dir = dir, device = "cpu")
    lost = S.open_session(plain, spec("org/missing"))
    events = ask!(lost, "hi")
    @test events[end].error.kind == :not_found
    @test !occursin(dir, events[end].error.message)
    nameless = S.open_session(plain, spec("missing"))
    @test ask!(nameless, "hi")[end].error.kind == :not_found

    # a model that fails while generating: the message has no details
    s = S.open_session(b, spec())
    model.hook = step -> step == 3 && error("secret detail of the failure")
    turn!(model, "abcdefghij"; eos = false)
    events = ask!(s, "hi")
    err = final_of(events)
    @test err isa S.StreamError
    @test err.error.kind == :backend_error
    @test !occursin("secret", err.error.message)
    @test occursin("secret detail", err.error.detail)
    @test S.status(s) == :closed
    model.hook = nothing

    # a failing model keeps the backend usable
    s = S.open_session(b, spec())
    turn!(model, "fine")
    @test text_of(ask!(s, "hi")) == "fine"

    # consumers that stop reading do not wedge the backend
    turn!(model, "abcdefghijklmnop"; eos = false)
    s = S.open_session(b, spec())
    ch = S.send!(s, words("hi"))
    close(ch)
    @test timedwait(() -> S.status(s) == :closed, 10.0) == :ok
    turn!(model, "fine")
    @test text_of(ask!(S.open_session(b, spec()), "hi")) == "fine"
end

@testset "discovery and check" begin
    root = mktempdir()
    function install(name; model_type = "qwen3")
        snap = joinpath(root, "models--" * replace(name, "/" => "--"), "snapshots", "abc")
        mkpath(snap)
        mkpath(joinpath(root, "models--" * replace(name, "/" => "--"), "refs"))
        write(joinpath(root, "models--" * replace(name, "/" => "--"), "refs", "main"), "abc")
        for f in ("config.json", "model.safetensors")
            cp(joinpath(FIXTURES, "tiny-qwen3", f), joinpath(snap, f))
        end
        cp(joinpath(FIXTURES, "tiny-tokenizer", "tokenizer.json"), joinpath(snap, "tokenizer.json"))
        return snap
    end
    snap = install("org/tiny")
    mkpath(joinpath(root, "models--org--empty", "snapshots", "abc"))
    mkpath(joinpath(root, "not-a-model"))

    b = Ext.LocalBackend(models_dir = root, device = "cpu")
    infos = S.list_models(b)
    @test [i.id for i in infos] == ["local/org/tiny"]
    info = infos[1]
    @test (info.backend, info.native) == ("local", "org/tiny")
    @test info.context_window == load_config(snap).max_positions
    @test :minimal in info.efforts

    capped = Ext.LocalBackend(models_dir = root, max_context = 100)
    @test S.list_models(capped)[1].context_window == min(100, info.context_window)
    @test isempty(S.list_models(Ext.LocalBackend(models_dir = joinpath(root, "none"))))

    st = S.check(b)
    @test st.name == "local"
    @test st.available
    @test st.logged_in === nothing
    @test occursin("1 model", st.message)
    @test occursin("cpu", st.message)
    @test startswith(st.version, "lLLM ")
    gpu = S.check(Ext.LocalBackend(device = "metal", models_dir = root))
    @test gpu.available == (Base.get_extension(lLLM, :lLLMMetalExt) !== nothing)

    # loading from the directory, and sharing the loaded model
    @test Ext._local_dir(b, "org/tiny") == snap
    @test Ext._local_dir(b, "org/other") === nothing
    @test Ext._local_dir(b, "other") === nothing
    @test Ext._local_dir(b, snap) == snap
    @test_throws ArgumentError Ext._local_dir(b, "org/../x")
    loaded = Ext._local_load!(b, "org/tiny")
    @test loaded.family == :qwen3
    @test loaded.limit == load_config(snap).max_positions
    @test Ext._local_load!(b, "org/tiny") === loaded
    @test Ext._local_load!(b, snap) !== loaded       # by path: its own entry
end
