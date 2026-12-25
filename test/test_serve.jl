# `lLLM.serve` (docs/protocol.md, docs/architecture.md section 17) on stand-in
# models, through in-process pipes: every request, the streams, the cache
# and the memory budget, errors, the queue, cancel and the end of the server.

Base.include(@__MODULE__, joinpath(@__DIR__, "serve_helpers.jl"))

using Logging

# The server logs what it did not expect to stderr; the tests that make it
# fail on purpose do not want that in the output.
quietly(f) = with_logger(f, NullLogger())

@testset "ready, models, status and the small requests" begin
    mktempdir() do dir
        fake_cache(dir)
        c, _ = start(; device = "cpu", models_dir = dir, max_context = 100)
        ready = wait_line(l -> get(l, "event", "") == "ready", c)
        @test ready["protocol"] == 1
        @test ready["version"] == string(pkgversion(lLLM))
        @test ready["device"] == "cpu"
        @test !haskey(ready, "id")

        r = terminal(ask(c, Dict("id" => "1", "op" => "models")))
        @test r["event"] == "result"
        names = [m["name"] for m in r["models"]]
        @test names == ["org/broken", "org/tiny"]
        windows = Dict(m["name"] => m["context_window"] for m in r["models"])
        @test windows["org/tiny"] == 100
        @test windows["org/broken"] === nothing
        @test all(m -> m["loaded"] == false, r["models"])

        r = terminal(ask(c, Dict("id" => "2", "op" => "status")))
        @test r["event"] == "result"
        @test r["device"] == "cpu"
        @test r["loaded"] == []
        @test r["sessions"] == 0
        @test r["cache_bytes"] == 0
        @test r["budget_bytes"] == 8 * 1024^3
        @test r["gpu_bytes"] === nothing
        @test (r["running"], r["waiting"]) == (0, 0)

        r = terminal(ask(c, Dict("id" => "3", "op" => "cancel", "target" => "x")))
        @test r["event"] == "result"
        @test r["found"] == false

        r = terminal(ask(c, Dict("id" => "4", "op" => "release", "session" => "no")))
        @test r == Dict("id" => "4", "event" => "result")

        r = terminal(ask(c, Dict("id" => "5", "op" => "shutdown")))
        @test r["event"] == "result"
        close_and_wait(c)
        @test isempty(c.bad)
    end
end

@testset "a text turn" begin
    model = Scripted()
    turn!(model, "Hello, friend.")
    c, loads = start("scripted" => model; device = "cpu")
    lines = ask(c, generate_request("a", [user("Hi there")]))
    @test [l["event"] for l in lines][[1, end]] == ["start", "end"]
    @test all(l -> l["event"] in ("start", "text", "end"), lines)
    @test lines[1]["prompt_tokens"] == terminal(lines)["usage"]["prompt_tokens"]
    @test joined(lines, "text") == "Hello, friend."
    @test all(l -> !isempty(l["text"]), kind(lines, "text"))
    last = terminal(lines)
    @test last["finish"] == "stop"
    @test last["usage"]["output_tokens"] == length(encode(tok, "Hello, friend."))
    @test last["usage"]["cached_tokens"] == 0
    @test last["usage"]["prompt_tokens"] == model.first[1][2]
    @test loads == [("scripted", :cpu)]

    r = terminal(ask(c, Dict("id" => "s", "op" => "status")))
    @test r["loaded"] == ["scripted"]
    @test r["sessions"] == 0         # no session: the cache is freed
    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "a reasoning turn and a tool-call turn" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu")
    turn!(model, "<think>\nplan it\n</think>\n\nThe answer.")
    lines = ask(c, generate_request("r", [user("q")]))
    @test joined(lines, "reasoning") == "plan it"
    @test joined(lines, "text") == "The answer."
    @test terminal(lines)["finish"] == "stop"
    kinds = [l["event"] for l in lines if l["event"] in ("reasoning", "text")]
    @test issorted(kinds; by = k -> k == "text")     # reasoning comes first

    args = """{"city": "Paris"}"""
    turn!(model, "Let me check.\n" * call_text("weather", args) * "\n" *
        call_text("weather", "{}"))
    tools = [Dict{String,Any}(
        "name" => "weather", "description" => "Weather of a city",
        "parameters" => JSON.parse(
            """{"type":"object","properties":{"city":{"type":"string"}}}"""
        )
    )]
    lines = ask(c, generate_request("t", [user("Weather?")]; tools))
    @test joined(lines, "text") == "Let me check."
    calls = kind(lines, "tool_call")
    @test length(calls) == 2
    @test calls[1]["name"] == "weather"
    @test JSON.parse(calls[1]["arguments"]) == JSON.parse(args)
    @test calls[1]["arguments"] isa String
    @test calls[2]["arguments"] == "{}"
    @test all(cl -> startswith(cl["call_id"], "call_"), calls)
    @test calls[1]["call_id"] != calls[2]["call_id"]
    @test terminal(lines)["finish"] == "tool_calls"
    @test terminal(lines)["usage"]["output_tokens"] > 0

    # ids of calls are unique over the whole life of the server
    turn!(model, call_text("weather", "{}"))
    lines2 = ask(c, generate_request("t2", [user("Again?")]; tools))
    ids = [cl["call_id"] for cl in vcat(calls, kind(lines2, "tool_call"))]
    @test length(unique(ids)) == 3
    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "stop strings and token limits" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu")
    turn!(model, "foo END bar")
    lines = ask(c, generate_request("a", [user("go")]; stop = ["END"]))
    @test terminal(lines)["finish"] == "stop_sequence"
    @test joined(lines, "text") == "foo "

    turn!(model, "one two three four five six seven")
    lines = ask(c, generate_request("b", [user("go")]; max_tokens = 3))
    @test terminal(lines)["finish"] == "length"
    @test terminal(lines)["usage"]["output_tokens"] == 3
    close_and_wait(c)
end

@testset "the cache of a session" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu")
    tools = [Dict{String,Any}("name" => "f", "description" => "")]
    turn!(model, call_text("f", "{}"))
    first_turn = [system("Be brief."), user("Call f.")]
    lines = ask(c, generate_request(
        "1", first_turn; session = "s", tools
    ))
    @test terminal(lines)["finish"] == "tool_calls"
    @test terminal(lines)["usage"]["cached_tokens"] == 0
    call = kind(lines, "tool_call")[1]

    second = vcat(first_turn, [
        Dict{String,Any}(
            "role" => "assistant", "content" => "",
            "tool_calls" => [Dict(
                "id" => call["call_id"], "name" => "f",
                "arguments" => call["arguments"]
            )]
        ),
        Dict{String,Any}(
            "role" => "tool", "tool_call_id" => call["call_id"],
            "content" => "done"
        )
    ])
    turn!(model, "Finished.")
    lines = ask(c, generate_request("2", second; session = "s", tools))
    usage = terminal(lines)["usage"]
    @test usage["cached_tokens"] > 0
    @test model.first[2] == (usage["cached_tokens"],
        usage["prompt_tokens"] - usage["cached_tokens"])

    r = terminal(ask(c, Dict("id" => "st", "op" => "status")))
    @test r["sessions"] == 1
    @test r["cache_bytes"] > 0

    # the same conversation again continues the cache, up to the last token
    turn!(model, "Finished.")
    lines = ask(c, generate_request("2b", second; session = "s", tools))
    usage = terminal(lines)["usage"]
    @test usage["cached_tokens"] > 0
    @test model.first[3][2] >= 1

    r = terminal(ask(c, Dict("id" => "rel", "op" => "release", "session" => "s")))
    @test r["event"] == "result"
    r = terminal(ask(c, Dict("id" => "st2", "op" => "status")))
    @test (r["sessions"], r["cache_bytes"]) == (0, 0)

    turn!(model, "Finished.")
    lines = ask(c, generate_request("3", second; session = "s", tools))
    @test terminal(lines)["usage"]["cached_tokens"] == 0
    @test model.first[4][1] == 0

    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "the whole prompt cached is not all cached" begin
    model = Scripted()
    turn!(model, "ok")
    c, _ = start("scripted" => model; device = "cpu")
    msgs = [user("Same again.")]
    ask(c, generate_request("1", msgs; session = "s"))
    # the prompt is a prefix of what the cache holds: all but the one token
    # that is run again for its logits
    turn!(model, "ok")
    lines = ask(c, generate_request("2", msgs; session = "s"))
    usage = terminal(lines)["usage"]
    @test usage["cached_tokens"] == usage["prompt_tokens"] - 1
    @test model.first[2] == (usage["cached_tokens"], 1)
    close_and_wait(c)
end

@testset "the memory budget takes the least recently used cache" begin
    model = Scripted()
    # one cache of the stand-in is 8192 bytes: two fit, three do not
    c, _ = start("scripted" => model; device = "cpu", memory_gb = 20000 / 1024^3)
    ask_in(id, session) = begin
        turn!(model, "ok")
        ask(c, generate_request(id, [user("hello $session")]; session))
    end
    ask_in("a1", "a")
    ask_in("b1", "b")
    r = terminal(ask(c, Dict("id" => "s1", "op" => "status")))
    @test r["sessions"] == 2
    @test r["cache_bytes"] <= r["budget_bytes"]

    ask_in("a2", "a")                         # a is the most recent now
    ask_in("c1", "c")                         # over the budget: b goes
    r = terminal(ask(c, Dict("id" => "s2", "op" => "status")))
    @test r["sessions"] == 2
    @test r["cache_bytes"] <= r["budget_bytes"]

    @test terminal(ask_in("a3", "a"))["usage"]["cached_tokens"] > 0
    @test terminal(ask_in("b2", "b"))["usage"]["cached_tokens"] == 0
    close_and_wait(c)
end

@testset "one session may exceed the budget alone" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu", memory_gb = 1000 / 1024^3)
    turn!(model, "ok")
    ask(c, generate_request("1", [user("x")]; session = "s"))
    r = terminal(ask(c, Dict("id" => "st", "op" => "status")))
    @test r["sessions"] == 1
    @test r["cache_bytes"] > r["budget_bytes"]
    turn!(model, "ok")
    lines = ask(c, generate_request("2", [user("x")]; session = "s"))
    @test terminal(lines)["usage"]["cached_tokens"] > 0
    close_and_wait(c)
end

function error_of(c, request)
    lines = ask(c, request)
    last  = terminal(lines)
    last["event"] == "error" || return "no error: $(last["event"])"
    @test last["id"] == request["id"]
    @test !isempty(last["message"])
    return last["kind"]
end

@testset "requests that cannot be served" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu", max_context = 60)
    ok = [user("hi")]
    n = Ref(0)
    bad(; kw...) = (n[] += 1; generate_request("e$(n[])", ok; kw...))

    @test error_of(c, generate_request("m", [user("x")]; model = "nobody/nothing")) ==
        "not_found"
    @test error_of(c, Dict("id" => "u", "op" => "dance")) == "invalid_request"
    @test error_of(c, Dict("id" => "u2")) == "invalid_request"
    @test error_of(c, Dict("id" => "u3", "op" => 3)) == "invalid_request"
    @test error_of(c, Dict("id" => "c", "op" => "cancel")) == "invalid_request"
    @test error_of(c, Dict("id" => "r", "op" => "release")) == "invalid_request"

    long = generate_request("long", [user("word "^100)])
    @test error_of(c, long) == "invalid_request"
    @test occursin("limit is 60", terminal(mine(c, "long"))["message"])

    for kw in (
                (max_tokens = 0,), (max_tokens = -1,), (max_tokens = "x",),
                (max_tokens = 1.5,), (max_tokens = true,),
                (temperature = -0.5,), (temperature = "hot",),
                (top_p = 0,), (top_p = 1.5,), (top_p = "x",),
                (seed = 1.5,), (seed = "a",), (seed = big(2)^70,),
                (stop = [""],), (stop = "END",), (stop = [1],),
                (thinking = "yes",), (tools = "f",), (tools = [3],),
                (tools = [Dict("description" => "no name")],),
                (tools = [Dict("name" => "f", "parameters" => 3)],),
                (session = "",), (session = 5,), (model = 3,), (model = "",)
            )
        @test error_of(c, bad(; kw...)) == "invalid_request"
    end
    for messages in (
                [], "hi", [3], [Dict("role" => "robot", "content" => "x")],
                [Dict("role" => "user", "content" => 3)],
                [Dict("role" => "user")],
                [user("a"), system("late")],
                [Dict("role" => "tool", "content" => "x")],
                [Dict("role" => "user", "content" => "x", "tool_calls" => [])],
                [Dict("role" => "assistant", "content" => "", "tool_calls" => 3)],
                [Dict("role" => "assistant", "content" => "", "tool_calls" => [3])],
                [Dict("role" => "assistant", "content" => "", "reasoning" => 3)]
            )
        request = Dict("id" => "mm$(n[] += 1)", "op" => "generate",
            "model" => "scripted", "messages" => messages)
        @test error_of(c, request) == "invalid_request"
    end
    request = Dict("id" => "nomsg", "op" => "generate", "model" => "scripted")
    @test error_of(c, request) == "invalid_request"
    request = Dict("id" => "nomodel", "op" => "generate", "messages" => ok)
    @test error_of(c, request) == "invalid_request"

    # the server went on, and nothing was loaded for the bad requests
    turn!(model, "fine")
    lines = ask(c, generate_request("good", ok))
    @test joined(lines, "text") == "fine"
    @test isempty(model.first[2:end])

    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "lines that are not requests" begin
    c, _ = start(; device = "cpu")
    wait_line(l -> get(l, "event", "") == "ready", c)
    send_raw(c, "this is not json\n")
    send_raw(c, "[1, 2]\n")
    send_raw(c, "\"text\"\n")
    send_raw(c, "{\"op\": \"status\"}\n")
    send_raw(c, "{\"id\": 5, \"op\": \"status\"}\n")
    send_raw(c, "{\"id\": null, \"op\": \"status\"}\n")
    send_raw(c, "\n")
    send_raw(c, "{\"id\": \"after\", \"op\": \"status\"}\n")
    lines = lines_of(c, "after")
    errors = [l for l in c.lines if get(l, "event", "") == "error"]
    @test length(errors) == 7
    @test all(e -> e["id"] === nothing && e["kind"] == "invalid_request", errors)
    @test terminal(lines)["event"] == "result"
    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "a line is one line" begin
    wire = lLLM._wire(Dict("text" => "a\nb\u2028c\u2029d\r"))
    @test count(==('\n'), wire) == 1
    @test endswith(wire, "\n")
    @test !occursin('\u2028', wire) && !occursin('\u2029', wire)
    @test JSON.parse(wire)["text"] == "a\nb\u2028c\u2029d\r"
end

@testset "a failing model" begin
    model = Scripted()
    c, _ = quietly(() -> start("scripted" => model; device = "cpu"))
    turn!(model, "ok")
    ask(c, generate_request("1", [user("a")]; session = "s"))
    model.hook = step -> error("the GPU is on fire")
    lines = ask(c, generate_request("2", [user("a"), user("b")]; session = "s"))
    last = terminal(lines)
    @test last["event"] == "error"
    @test last["kind"] == "backend_error"
    @test occursin("on fire", last["message"])
    r = terminal(ask(c, Dict("id" => "st", "op" => "status")))
    @test r["sessions"] == 0                 # the cache is not trusted
    model.hook = nothing
    turn!(model, "recovered")
    lines = ask(c, generate_request("3", [user("a")]; session = "s"))
    @test joined(lines, "text") == "recovered"
    @test terminal(lines)["usage"]["cached_tokens"] == 0
    close_and_wait(c)
end

@testset "sampling options and the seed" begin
    model = Folded(tiny)
    c, _ = start("tiny" => model; device = "cpu")
    run(id; kw...) = ask(c, generate_request(
        id, [user("hello")]; model = "tiny", max_tokens = 12, kw...
    ))
    a = run("a"; temperature = 1.5, top_p = 0.95, seed = 7)
    b = run("b"; temperature = 1.5, top_p = 0.95, seed = 7)
    d = run("d"; temperature = 1.5, top_p = 0.95, seed = 8)
    @test terminal(a)["event"] == "end"
    @test joined(a, "text") == joined(b, "text")
    @test terminal(a)["usage"]["output_tokens"] ==
        terminal(b)["usage"]["output_tokens"]
    g1 = run("g1"; temperature = 0)
    g2 = run("g2"; temperature = 0)
    @test joined(g1, "text") == joined(g2, "text")
    @test terminal(d)["event"] == "end"
    close_and_wait(c)
end

@testset "the context limit" begin
    model = Scripted()
    c, _ = start("scripted" => model; device = "cpu", max_context = 40)
    turn!(model, "word " ^ 100)
    lines = ask(c, generate_request("1", [user("hi")]))
    last = terminal(lines)
    @test last["finish"] == "length"
    @test last["usage"]["prompt_tokens"] + last["usage"]["output_tokens"] == 40
    close_and_wait(c)
end

@testset "requests wait for their turn, in order" begin
    model = Scripted()
    reached, go = hold!(model)
    c, _ = start("scripted" => model; device = "cpu")
    send(c, generate_request("one", [user("1")]))
    take!(reached)
    send(c, generate_request("two", [user("2")]))
    send(c, generate_request("three", [user("3")]))
    send(c, generate_request("four", [user("4")]))
    r = terminal(ask(c, Dict("id" => "st", "op" => "status")))
    @test (r["running"], r["waiting"]) == (1, 3)

    # nothing is written for a request that waits
    @test isempty(mine(c, "two"))
    @test isempty(mine(c, "three"))

    # models and status are answered during the generation
    r = terminal(ask(c, Dict("id" => "mo", "op" => "models")))
    @test r["event"] == "result"

    r = terminal(ask(c, Dict("id" => "x", "op" => "cancel", "target" => "three")))
    @test r["found"] == true
    lines = lines_of(c, "three")
    @test [l["event"] for l in lines] == ["end"]
    @test lines[1]["finish"] == "interrupted"
    @test lines[1]["usage"]["output_tokens"] == 0
    r = terminal(ask(c, Dict("id" => "st2", "op" => "status")))
    @test (r["running"], r["waiting"]) == (1, 2)

    put!(go, true)
    for id in ("one", "two", "four")
        @test terminal(lines_of(c, id))["event"] == "end"
    end
    starts = [l["id"] for l in c.lines if get(l, "event", "") == "start"]
    @test starts == ["one", "two", "four"]
    r = terminal(ask(c, Dict("id" => "st3", "op" => "status")))
    @test (r["running"], r["waiting"]) == (0, 0)
    close_and_wait(c)
    @test isempty(c.bad)
end

@testset "cancel of a running request" begin
    model = Scripted()
    turn!(model, join(("word$i " for i in 1:50)))
    reached, go = hold!(model; at = 6)
    c, _ = start("scripted" => model; device = "cpu")
    send(c, generate_request("long", [user("go")]; session = "s"))
    take!(reached)
    r = terminal(ask(c, Dict("id" => "k", "op" => "cancel", "target" => "long")))
    @test r["found"] == true
    put!(go, true)
    lines = lines_of(c, "long")
    last = terminal(lines)
    @test last["event"] == "end"
    @test last["finish"] == "interrupted"
    @test 0 < last["usage"]["output_tokens"] < 50
    @test !isempty(joined(lines, "text"))       # what was sent stands

    r = terminal(ask(c, Dict("id" => "k2", "op" => "cancel", "target" => "long")))
    @test r["found"] == false
    # the session goes on from the cache
    model.hook = nothing
    turn!(model, "ok")
    lines = ask(c, generate_request("next", [user("go")]; session = "s"))
    @test terminal(lines)["event"] == "end"
    close_and_wait(c)
end

@testset "a busy session" begin
    model = Scripted()
    reached, go = hold!(model)
    c, _ = start("scripted" => model; device = "cpu")
    send(c, generate_request("run", [user("go")]; session = "s"))
    take!(reached)
    @test error_of(c, generate_request("again", [user("go")]; session = "s")) ==
        "invalid_request"
    @test error_of(c, Dict("id" => "rel", "op" => "release", "session" => "s")) ==
        "invalid_request"
    send(c, generate_request("run", [user("go")]))
    err = wait_line(l -> get(l, "event", "") == "error" &&
        get(l, "id", "") == "run", c)
    @test err["kind"] == "invalid_request"
    @test occursin("in use", err["message"])

    ask(c, Dict("id" => "k", "op" => "cancel", "target" => "run"))
    put!(go, true)
    wait_line(l -> get(l, "event", "") == "end" && l["id"] == "run", c)
    r = terminal(ask(c, Dict("id" => "rel2", "op" => "release", "session" => "s")))
    @test r["event"] == "result"
    close_and_wait(c)
end

@testset "shutdown ends running and waiting streams as interrupted" begin
    model = Scripted()
    reached, go = hold!(model)
    c, _ = start("scripted" => model; device = "cpu")
    send(c, generate_request("run", [user("go")]))
    take!(reached)
    send(c, generate_request("wait", [user("go")]))
    send(c, Dict("id" => "bye", "op" => "shutdown"))
    sleep(0.1)                  # the reader has taken the line and waits
    put!(go, true)
    lines = lines_of(c, "bye")
    @test terminal(lines)["event"] == "result"
    timedwait(() -> istaskdone(c.server), 30.0)
    @test istaskdone(c.server)
    wait(c.server)
    for id in ("run", "wait")
        last = terminal(mine(c, id))
        @test last["event"] == "end"
        @test last["finish"] == "interrupted"
    end
    # the ends come before the answer to `shutdown`
    pos(id) = findfirst(l -> get(l, "id", "") == id && l["event"] in TERMINAL, c.lines)
    @test pos("run") < pos("bye") && pos("wait") < pos("bye")
    wait(c.reader)
    @test isempty(c.bad)
end

@testset "the end of the input ends the server" begin
    model = Scripted()
    reached, go = hold!(model)
    c, _ = start("scripted" => model; device = "cpu")
    send(c, generate_request("run", [user("go")]; session = "s"))
    take!(reached)
    send(c, generate_request("wait", [user("go")]))
    close(c.input)
    sleep(0.1)
    put!(go, true)
    status = timedwait(() -> istaskdone(c.server), 30.0)
    @test status == :ok
    wait(c.server)
    wait(c.reader)
    for id in ("run", "wait")
        last = terminal(mine(c, id))
        @test (last["event"], last["finish"]) == ("end", "interrupted")
    end
    @test isempty(c.bad)

    # the same without a running request
    c, _ = start("scripted" => Scripted(); device = "cpu")
    wait_line(l -> get(l, "event", "") == "ready", c)
    close_and_wait(c)
end

@testset "the lines of different requests interleave whole" begin
    model = Folded(tiny)
    c, _ = start("tiny" => model; device = "cpu")
    for i in 1:6
        send(c, generate_request("g$i", [user("hello $i")]; model = "tiny",
            max_tokens = 5, session = "s$i"))
        send(c, Dict("id" => "st$i", "op" => "status"))
    end
    for i in 1:6
        @test terminal(lines_of(c, "g$i"))["event"] == "end"
    end
    close_and_wait(c)
    @test isempty(c.bad)
    @test length(c.raw) == length(c.lines)
end

@testset "the device" begin
    model = Scripted()
    # without Metal.jl, `auto` is the CPU and `metal` is refused
    c, loads = start("scripted" => model)
    ready = wait_line(l -> get(l, "event", "") == "ready", c)
    @test ready["device"] == (Base.get_extension(lLLM, :lLLMMetalExt) === nothing ?
        "cpu" : "metal")
    close_and_wait(c)
    if Base.get_extension(lLLM, :lLLMMetalExt) === nothing
        @test_throws ArgumentError serve(
            IOBuffer(), IOBuffer(); device = "metal"
        )
    end
    @test_throws ArgumentError serve(
        IOBuffer(), IOBuffer(); device = "gpu"
    )
    @test_throws ArgumentError serve(
        IOBuffer(), IOBuffer(); memory_gb = 0
    )
    @test_throws ArgumentError serve(
        IOBuffer(), IOBuffer(); max_context = 0
    )
end

#______________________________________________________________________________
# Connecting to a client that listens on a socket (protocol.md, section 9)
#

using Sockets

# A short path: a socket path has at most about 100 bytes.
function socket_in(dir)
    path = joinpath(dir, "l.sock")
    @assert ncodeunits(path) < 100 "socket path too long: $path"
    return path
end

# The listener side: waits for a connection and wraps it as a Client whose
# server task is the connecting function.
function accept_client(listener, server::Task; timeout = 30.0)
    sock = nothing
    t = @async accept(listener)
    status = timedwait(() -> istaskdone(t), timeout)
    status == :ok || error("nobody connected")
    sock = fetch(t)
    return attach(sock, sock, server)
end

@testset "connecting to a client: ready, a turn, a lost connection" begin
    mktempdir() do dir
        path     = socket_in(dir)
        listener = Sockets.listen(path)
        model    = Scripted()
        loader, loads = stand_ins("scripted" => model)
        server = @async serve_connect(path; device = "cpu", loader, interval = 0.05)
        try
            c = accept_client(listener, server)
            ready = wait_line(l -> get(l, "event", "") == "ready", c)
            @test ready["pid"] == getpid()
            @test ready["protocol"] == 1

            turn!(model, "Hello, friend.")
            lines = ask(c, generate_request("a", [user("Hi")]; session = "s"))
            @test joined(lines, "text") == "Hello, friend."
            turn!(model, "Hello, friend.")
            lines = ask(c, generate_request("a2", [user("Hi")]; session = "s"))
            @test terminal(lines)["usage"]["cached_tokens"] > 0

            # the connection breaks during a slow stream
            turn!(model, join(("word$i " for i in 1:50)))
            reached, go = hold!(model; at = 4)
            send(c, generate_request("slow", [user("go")]; session = "s2"))
            take!(reached)
            close(c.input)
            sleep(0.1)
            put!(go, true)
            wait(c.reader)

            c2 = accept_client(listener, server)
            wait_line(l -> get(l, "event", "") == "ready", c2)
            @test !istaskdone(server)
            @test c2.lines[1]["pid"] == getpid()
            r = terminal(ask(c2, Dict("id" => "st", "op" => "status")))
            @test r["sessions"] == 0
            @test r["cache_bytes"] == 0
            @test (r["running"], r["waiting"]) == (0, 0)
            @test r["loaded"] == ["scripted"]

            model.hook = nothing
            turn!(model, "Hello, friend.")
            lines = ask(c2, generate_request("b", [user("Hi")]; session = "s"))
            @test terminal(lines)["usage"]["cached_tokens"] == 0
            @test loads == [("scripted", :cpu)]
            # nothing of the old connection reached the new one
            @test all(l -> get(l, "id", "b") in ("st", "b"), c2.lines)

            r = terminal(ask(c2, Dict("id" => "bye", "op" => "shutdown")))
            @test r["event"] == "result"
            @test timedwait(() -> istaskdone(server), 30.0) == :ok
            wait(server)
            wait(c2.reader)
            @test isempty(c.bad) && isempty(c2.bad)
        finally
            close(listener)
            istaskdone(server) || schedule(server, InterruptException(); error = true)
        end
    end
end

@testset "started before anybody listens" begin
    mktempdir() do dir
        path   = socket_in(dir)
        model  = Scripted()
        loader, _ = stand_ins("scripted" => model)
        server = @async serve_connect(path; device = "cpu", loader, interval = 0.1)
        sleep(0.3)
        @test !istaskdone(server)
        listener = Sockets.listen(path)
        try
            t0 = time()
            c = accept_client(listener, server; timeout = 5.0)
            @test time() - t0 < 2.0
            wait_line(l -> get(l, "event", "") == "ready", c)
            ask(c, Dict("id" => "bye", "op" => "shutdown"))
            @test timedwait(() -> istaskdone(server), 30.0) == :ok
            wait(server)
        finally
            close(listener)
            istaskdone(server) || schedule(server, InterruptException(); error = true)
        end
    end
end

@testset "main connects with --connect" begin
    mktempdir() do dir
        path     = socket_in(dir)
        listener = Sockets.listen(path)
        model    = Scripted()
        loader, _ = stand_ins("scripted" => model)
        code = Ref(-1)
        server = @async code[] = lLLM.main(
            ["serve", "--connect", path, "--device", "cpu"];
            loader, interval = 0.05
        )
        try
            c = accept_client(listener, server)
            wait_line(l -> get(l, "event", "") == "ready", c)
            ask(c, Dict("id" => "bye", "op" => "shutdown"))
            @test timedwait(() -> istaskdone(server), 30.0) == :ok
            wait(server)
            @test code[] == 0
        finally
            close(listener)
        end
    end
    @test quietly(() -> lLLM.main(["serve", "--connect"])) == 2
    @test quietly(() -> lLLM.main(["serve", "--connect="])) == 2
end
