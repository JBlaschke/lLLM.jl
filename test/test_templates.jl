const JSON = lLLM.JSON

function to_message(m)
    calls = lLLM.ToolCall[]
    for tc in get(m, "tool_calls", [])
        f = tc["function"]
        push!(calls, lLLM.ToolCall("", f["name"], f["arguments"]))
    end
    return lLLM.ChatMessage(
        Symbol(m["role"]), m["content"];
        reasoning = get(m, "reasoning_content", ""), tool_calls = calls
    )
end

function to_tool(t)
    f = t["function"]
    return lLLM.Tool(f["name"], f["description"], f["parameters"])
end

cases = JSON.parse(read(joinpath(FIXTURES, "template_cases_qwen3.json"), String))

@testset "render_prompt matches the Qwen3 template" begin
    @test length(cases) >= 30
    for c in cases
        messages = [to_message(m) for m in c["messages"]]
        tools    = [to_tool(t) for t in c["tools"]]
        got = lLLM.render_prompt(
            :qwen3, messages, tools;
            add_generation_prompt = c["add_generation_prompt"],
            thinking = c["enable_thinking"]
        )
        @test got == c["rendered"]
    end
end

@testset "unknown family" begin
    @test_throws ArgumentError lLLM.render_prompt(
        :nope, [lLLM.ChatMessage(:user, "x")]
    )
end

@testset "python json formatting" begin
    pj = lLLM._py_json
    @test pj(nothing) == "null"
    @test pj([1, 2.0, true, "é\n\u0001\x7f"]) == "[1, 2.0, true, \"é\\n\\u0001\x7f\"]"
    @test pj(1e-5) == "1e-05"
    @test pj(1e16) == "1e+16"
    @test pj(1e15) == "1000000000000000.0"
    @test pj(123456.789) == "123456.789"
    @test pj(0.0001) == "0.0001"
    @test pj(0.00012345) == "0.00012345"
    @test pj(1.5e-7) == "1.5e-07"
    @test pj(-2.5e300) == "-2.5e+300"
    @test pj(-0.0) == "-0.0"
    @test pj(big"12345678901234567890") == "12345678901234567890"
    @test pj(JSON.parse("""{"b": 1, "a": {"z": [], "y": {}}}""")) ==
        """{"b": 1, "a": {"z": [], "y": {}}}"""
end

@testset "tool schema keeps key order from JSON.parse" begin
    text = """{"z": 1, "a": 2, "m": {"y": 1, "b": 2}}"""
    t = lLLM.Tool("f", "d", JSON.parse(text))
    out = lLLM.render_prompt(:qwen3, [lLLM.ChatMessage(:user, "x")], [t])
    @test occursin("\"parameters\": $text}}", out)
end
