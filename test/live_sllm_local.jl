# The `local` backend with the real Qwen3-0.6B (on the CPU): a short turn
# through the backend, cache reuse in a second turn, and a tool call.
# Generations are short and thinking is off.

const S   = sLLM
const Ext = Base.get_extension(lLLM, :lLLMsLLMExt)

@test model_dir("Qwen/Qwen3-0.6B") !== nothing

if model_dir("Qwen/Qwen3-0.6B") !== nothing
    b     = Ext.LocalBackend(device = "cpu")
    name  = "Qwen/Qwen3-0.6B"
    spec  = S.SessionSpec(model = name, effort = :minimal)
    words(t) = S.ContentPart[S.TextPart(t)]

    @testset "models and check" begin
        @test "local/$name" in [i.id for i in S.list_models(b)]
        @test S.check(b).available
    end

    @testset "two turns" begin
        s = S.open_session(b, spec)
        o = S.TurnOptions(max_output_tokens = 24, temperature = 0.0)
        e1 = collect(S.send!(s, words("Say hello in one short sentence."); options = o))
        @test e1[1] isa S.MessageStart
        @test e1[end] isa S.MessageEnd
        @test e1[end].stop_reason in (:end_turn, :max_tokens)
        @test !isempty(join(e.text for e in e1 if e isa S.TextDelta))
        u1 = e1[end].usage
        @test u1.output_tokens > 0
        @test u1.cache_read_tokens == 0

        e2 = collect(S.send!(s, words("Now say goodbye."); options = o))
        u2 = e2[end].usage
        @test u2.cache_read_tokens > 0
        @test u2.input_tokens < u1.input_tokens + u1.output_tokens + 20
        @test S.status(s) == :idle
        close(s)
    end

    @testset "a tool call" begin
        tools = [S.ToolSpec(
            "get_weather", "Get the weather of a city",
            S.parse_json("""{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}""")
        )]
        s = S.open_session(b, S.SessionSpec(
            model = name, effort = :minimal, tools = tools
        ))
        o = S.TurnOptions(max_output_tokens = 60, temperature = 0.0)
        events = collect(S.send!(
            s, words("What is the weather in Paris? Use the tool."); options = o
        ))
        @test events[end] isa S.MessageEnd
        @test events[end].stop_reason == :tool_use
        calls = S.pending_tool_calls(s)
        @test [c.name for c in calls] == ["get_weather"]
        @test S.parse_json(calls[1].arguments)["city"] == "Paris"
        close(s)
    end

    S.shutdown!(b)
end
