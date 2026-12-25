using Random

const CALL_F = """<tool_call>
{"name": "f", "arguments": {"a": 1}}
</tool_call>"""
const CALL_G = """<tool_call>
{"name": "g", "arguments": {}}
</tool_call>"""

# merged events: (:text, s), (:reasoning, s), (:call, name, arguments)
function normalize(events)
    out = Tuple[]
    for ev in events
        if ev isa lLLM.ToolCallEvent
            push!(out, (:call, ev.call.name, ev.call.arguments))
            continue
        end
        kind = ev isa lLLM.TextEvent ? :text : :reasoning
        if !isempty(out) && out[end][1] === kind
            out[end] = (kind, out[end][2] * ev.text)
        else
            push!(out, (kind, ev.text))
        end
    end
    return out
end

function parse_pieces(pieces; kwargs...)
    p = lLLM.StreamParser(:qwen3; kwargs...)
    events = lLLM.ParseEvent[]
    for piece in pieces
        append!(events, lLLM.feed!(p, piece))
    end
    append!(events, lLLM.finish!(p))
    return normalize(events)
end

function random_cut(rng, s)
    chars  = collect(s)
    pieces = String[]
    i = 1
    while i <= length(chars)
        k = rand(rng, 1:8)
        push!(pieces, String(chars[i:min(i + k - 1, end)]))
        i += k
    end
    return pieces
end

# text, reasoning, calls (as name => arguments) of a normalized list
function summary(events)
    text = join([e[2] for e in events if e[1] === :text])
    reas = join([e[2] for e in events if e[1] === :reasoning])
    calls = [e[2] => e[3] for e in events if e[1] === :call]
    return (text, reas, calls)
end

cases = [
    "thinking then answer" =>
        ("<think>\nLet me think.\n</think>\n\nThe answer.",
         ("The answer.", "Let me think.", [])),
    "answer only" =>
        ("Just an answer.", ("Just an answer.", "", [])),
    "thinking then two tool calls" =>
        ("<think>\nhm\n</think>\n\n$CALL_F\n$CALL_G",
         ("", "hm", ["f" => "{\"a\": 1}", "g" => "{}"])),
    "text then a tool call" =>
        ("Let me check.\n$CALL_F",
         ("Let me check.", "", ["f" => "{\"a\": 1}"])),
    "text with two newlines before a call" =>
        ("a\n\n$CALL_F", ("a\n", "", ["f" => "{\"a\": 1}"])),
    "thinking, text, call" =>
        ("<think>\nr\n</think>\n\nok\n$CALL_F",
         ("ok", "r", ["f" => "{\"a\": 1}"])),
    "malformed tool call" =>
        ("x\n<tool_call>\n{\"name\": \"f\", \"arguments\": }\n</tool_call>",
         ("x\n<tool_call>\n{\"name\": \"f\", \"arguments\": }\n</tool_call>",
          "", [])),
    "tool call that is no object" =>
        ("<tool_call>\n[1, 2]\n</tool_call>",
         ("<tool_call>\n[1, 2]\n</tool_call>", "", [])),
    "arguments not an object" =>
        ("<tool_call>\n{\"name\": \"f\", \"arguments\": \"{}\"}\n</tool_call>",
         ("<tool_call>\n{\"name\": \"f\", \"arguments\": \"{}\"}\n" *
          "</tool_call>", "", [])),
    "good call after a malformed one" =>
        ("<tool_call>\nnope\n</tool_call>\n$CALL_F",
         ("<tool_call>\nnope\n</tool_call>", "", ["f" => "{\"a\": 1}"])),
    "unclosed tool call, valid json" =>
        ("t\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n",
         ("t", "", ["f" => "{\"a\": 1}"])),
    "unclosed tool call, cut json" =>
        ("abc <tool_call>\n{\"name\": \"f\", \"argu",
         ("abc <tool_call>\n{\"name\": \"f\", \"argu", "", [])),
    "unclosed opening tag" =>
        ("abc <tool_ca", ("abc <tool_ca", "", [])),
    "unclosed think" =>
        ("<think>\nstill thinking\n", ("", "still thinking", [])),
    "unclosed closing tag in think" =>
        ("<think>\nabc</thi", ("", "abc</thi", [])),
    "a < that starts no tag" =>
        ("a < b and c <d> e </ f <t", ("a < b and c <d> e </ f <t", "", [])),
    "non-ascii" =>
        ("<think>\nÜber 東京 🚀\n</think>\n\nGrüße, 世界 😀 <é>",
         ("Grüße, 世界 😀 <é>", "Über 東京 🚀", [])),
    "empty reasoning" =>
        ("<think>\n\n</think>\n\nanswer", ("answer", "", [])),
    "reasoning newlines are stripped" =>
        ("<think>\n\n\nr1\n\nr2\n\n\n</think>\n\n\nanswer",
         ("answer", "r1\n\nr2", [])),
    "text before think" =>
        ("pre <think>\nr\n</think>\nanswer", ("pre answer", "r", [])),
    "text newline before think is kept" =>
        ("pre\n<think>\nr\n</think>\nanswer", ("pre\nanswer", "r", [])),
    "second think block" =>
        ("<think>\na\n</think>\n\nx<think>\nb\n</think>\ny",
         ("xy", "ab", [])),
    "think tag inside reasoning is literal" =>
        ("<think>\na <think> b <tool_call> c\n</think>\nz",
         ("z", "a <think> b <tool_call> c", [])),
    "stray closing think is text" =>
        ("x</think>y", ("x</think>y", "", [])),
    "stray closing tool_call is text" =>
        ("x</tool_call>y", ("x</tool_call>y", "", [])),
    "tool call directly after think" =>
        ("<think>\nr\n</think>\n\n$CALL_F",
         ("", "r", ["f" => "{\"a\": 1}"])),
    "calls separated by blank lines" =>
        ("$CALL_F\n\n\n$CALL_G\n", ("", "", ["f" => "{\"a\": 1}", "g" => "{}"])),
    "text after a call" =>
        ("$CALL_F\nthen text", ("then text", "", ["f" => "{\"a\": 1}"])),
    "trailing newline of an answer" =>
        ("answer\n", ("answer\n", "", [])),
    "trailing newlines of an answer" =>
        ("answer\n\n\n", ("answer\n\n\n", "", [])),
    "leading newlines of the answer" =>
        ("\n\nanswer", ("answer", "", [])),
    "only newlines" => ("\n\n", ("", "", [])),
    "empty" => ("", ("", "", [])),
    "arguments text kept as written" =>
        ("<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":  1,\"b\":[1, 2.50]," *
         "\"c\": \"\\\"arguments\\\": }\"}}</tool_call>",
         ("", "", ["f" => "{\"a\":  1,\"b\":[1, 2.50],\"c\": " *
                          "\"\\\"arguments\\\": }\"}"])),
    "arguments before name, extra keys" =>
        ("<tool_call>\n{\"id\": 1, \"arguments\": {\"x\": {\"y\": []}}, " *
         "\"name\": \"h\"}\n</tool_call>",
         ("", "", ["h" => "{\"x\": {\"y\": []}}"])),
    "non-ascii arguments" =>
        ("<tool_call>\n{\"name\": \"f\", \"arguments\": {\"c\": \"Zürich\"}}\n" *
         "</tool_call>", ("", "", ["f" => "{\"c\": \"Zürich\"}"])),
]

@testset "parser: $name" for (name, (input, expected)) in cases
    whole = parse_pieces([input])
    @test summary(whole) == expected
    @test parse_pieces(string.(collect(input))) == whole
    chars = collect(input)
    for i in 0:length(chars)
        pieces = [String(chars[1:i]), String(chars[i + 1:end])]
        @test parse_pieces(pieces) == whole
    end
    rng = Random.Xoshiro(20261225)
    for _ in 1:200
        @test parse_pieces(random_cut(rng, input)) == whole
    end
end

@testset "parser: reasoning = true starts inside thinking" begin
    ev = parse_pieces(["r1\nr2\n</think>\n\nanswer"]; reasoning = true)
    @test summary(ev) == ("answer", "r1\nr2", [])
    ev = parse_pieces(string.(collect("\nr\n</think>\nok")); reasoning = true)
    @test summary(ev) == ("ok", "r", [])
end

@testset "parser: finish! twice, feed! after finish!" begin
    p = lLLM.StreamParser(:qwen3)
    lLLM.feed!(p, "abc <")
    ev = lLLM.finish!(p)
    @test normalize(ev) == [(:text, "<")]
    @test isempty(lLLM.finish!(p))
    @test_throws ArgumentError lLLM.feed!(p, "x")
    @test_throws ArgumentError lLLM.StreamParser(:nope)
end

@testset "parser: nothing is held back that cannot be a tag" begin
    function emitted(s)
        p = lLLM.StreamParser(:qwen3)
        return summary(normalize(lLLM.feed!(p, s)))
    end
    @test emitted("a < b")[1] == "a < b"
    @test emitted("abc<")[1] == "abc"
    @test emitted("abc<th")[1] == "abc"
    @test emitted("abc<tx")[1] == "abc<tx"
    @test emitted("abc</think")[1] == "abc"
    @test emitted("abc</tool_call")[1] == "abc</tool_call"
    @test emitted("abc<think>")[1] == "abc"
    @test emitted("abc\n")[1] == "abc"
    @test emitted("abc\n\n")[1] == "abc\n"
    @test emitted("\n\nabc")[1] == "abc"
    @test emitted("<think>\nabc")[2] == "abc"
    @test emitted("<think>\nabc\n\n")[2] == "abc"
    @test emitted("<think>\nabc\n\nd")[2] == "abc\n\nd"
    @test emitted("<think>\nabc</thi")[2] == "abc"
    @test emitted("<think>\nabc<tool_ca")[2] == "abc<tool_ca"
    @test emitted("<think>\nabc</tx")[2] == "abc</tx"

    # the call arrives whole, when its closing tag does
    p = lLLM.StreamParser(:qwen3)
    @test isempty(lLLM.feed!(p, "<tool_call>\n{\"name\": \"f\", "))
    @test isempty(lLLM.feed!(p, "\"arguments\": {}}\n</tool_cal"))
    ev = lLLM.feed!(p, "l>")
    @test length(ev) == 1 && ev[1] isa lLLM.ToolCallEvent
    @test ev[1].call == lLLM.ToolCall("", "f", "{}")
end

# Round trip. The assistant message built from the parser output renders,
# after the prompt that preceded it, as exactly what was generated plus
# "<|im_end|>\n", provided the generated text is canonical:
#   <think>\n REASONING \n</think>\n\n TEXT
#   (\n <tool_call>\n{"name": N, "arguments": A}\n</tool_call>)*
# where REASONING and TEXT do not start with a newline, REASONING does not
# end with one, and the first "\n" before a call is absent when TEXT is.
# With thinking disabled the "<think>...</think>\n\n" part is in the
# prompt and not generated. Anything else is rewritten into this form.
function assistant_message(events)
    s = summary(events)
    calls = [lLLM.ToolCall("", n, a) for (n, a) in s[3]]
    return lLLM.ChatMessage(
        :assistant, s[1]; reasoning = s[2], tool_calls = calls
    )
end

tools = [lLLM.Tool("f", "does f", lLLM.JSON.parse("""{"type": "object"}"""))]

@testset "round trip through render_prompt" begin
    history = [lLLM.ChatMessage(:system, "S"), lLLM.ChatMessage(:user, "Q")]
    tool_call(n) = "<tool_call>\n{\"name\": \"$n\", \"arguments\": " *
                   "{\"k\": [1, 2.5], \"s\": \"é\"}}\n</tool_call>"
    thinking_texts = [
        "<think>\nr\n</think>\n\nanswer",
        "<think>\nr1\nr2\n\nr3\n</think>\n\nanswer\n",
        "<think>\n\n</think>\n\nanswer",
        "<think>\nr\n</think>\n\nok\n$(tool_call("f"))",
        "<think>\nr\n</think>\n\n$(tool_call("f"))\n$(tool_call("g"))",
        "<think>\nr\n</think>\n\nok\n\n$(tool_call("f"))\n$(tool_call("g"))",
        "<think>\n\n</think>\n\n$(tool_call("f"))",
        "<think>\nÜber 東京\n</think>\n\nGrüße 🚀",
    ]
    plain_texts = [
        "answer",
        "answer\n",
        "ok\n$(tool_call("f"))",
        "$(tool_call("f"))\n$(tool_call("g"))",
        "a\n\n$(tool_call("f"))",
        "Grüße, 世界",
    ]
    for tl in (lLLM.Tool[], tools), text in thinking_texts
        prompt = lLLM.render_prompt(:qwen3, history, tl)
        msg    = assistant_message(parse_pieces(string.(collect(text))))
        full   = lLLM.render_prompt(
            :qwen3, [history; msg], tl; add_generation_prompt = false
        )
        @test full == prompt * text * "<|im_end|>\n"
    end
    for tl in (lLLM.Tool[], tools), text in plain_texts
        prompt = lLLM.render_prompt(:qwen3, history, tl; thinking = false)
        msg    = assistant_message(parse_pieces(string.(collect(text))))
        full   = lLLM.render_prompt(
            :qwen3, [history; msg], tl; add_generation_prompt = false
        )
        @test full == prompt * text * "<|im_end|>\n"
    end

    # not canonical: rewritten to the canonical form
    text = "<think>\n\nr\n\n</think>\n\n\nanswer"
    msg  = assistant_message(parse_pieces([text]))
    full = lLLM.render_prompt(
        :qwen3, [history; msg], tools; add_generation_prompt = false
    )
    prompt = lLLM.render_prompt(:qwen3, history, tools)
    @test full == prompt * "<think>\nr\n</think>\n\nanswer<|im_end|>\n"
end
