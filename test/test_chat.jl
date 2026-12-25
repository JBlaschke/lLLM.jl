@testset "ToolCall" begin
    tc = lLLM.ToolCall("", "f", "{}")
    @test tc.id == "" && tc.name == "f" && tc.arguments == "{}"
end

@testset "ChatMessage" begin
    m = lLLM.ChatMessage(:user, "hi")
    @test m.role === :user
    @test m.content == "hi"
    @test m.reasoning == ""
    @test isempty(m.tool_calls)
    @test m.tool_call_id == ""

    calls = [lLLM.ToolCall("", "f", "{}")]
    a = lLLM.ChatMessage(
        :assistant, "x"; reasoning = "r", tool_calls = calls
    )
    @test a.reasoning == "r"
    @test a.tool_calls == calls
    @test a.tool_calls isa Vector{lLLM.ToolCall}

    t = lLLM.ChatMessage(:tool, "out"; tool_call_id = "c1")
    @test t.tool_call_id == "c1"

    s = lLLM.ChatMessage(:system, SubString("abc", 1, 2))
    @test s.content == "ab"
end

@testset "Tool" begin
    t = lLLM.Tool("f", "does f", lLLM.JSON.parse("""{"type": "object"}"""))
    @test t.name == "f"
    @test t.description == "does f"
    @test t.parameters["type"] == "object"
end
