# The `local` backend inside sLLM's Engine: built from a configuration,
# model discovery, chat through the Engine, and the HTTP API over a real
# listener (OpenAI chat completions, streamed and not).

Base.include(@__MODULE__, joinpath(@__DIR__, "env_sllm", "helpers.jl"))

function config_with(options = Dict{String,Any}())
    return S.parse_config(
        Dict(
            "backends" => Dict("local" => options),
            "models" => [Dict(
                "id" => "loc", "backend" => "local", "model" => "scripted"
            )],
        );
        env = Dict{String,String}()
    )
end

function raw_post(port, path, body)
    sock = Sockets.connect(Sockets.ip"127.0.0.1", port)
    try
        payload = S.json_string(body)
        write(
            sock,
            "POST $path HTTP/1.1\r\nHost: 127.0.0.1\r\n",
            "Content-Type: application/json\r\nConnection: close\r\n",
            "Content-Length: $(sizeof(payload))\r\n\r\n", payload
        )
        return String(read(sock))
    finally
        close(sock)
    end
end

@testset "built from the configuration" begin
    cfg    = config_with(Dict{String,Any}("device" => "cpu", "memory_gb" => 1))
    engine = S.Engine(cfg)
    b      = engine.backends["local"]
    @test b isa Ext.LocalBackend
    @test (b.device, b.memory_bytes) == ("cpu", 1024^3)
    S.shutdown!(b)

    # a bad option is an error of the configuration, not of a request
    @test_throws ArgumentError S.Engine(config_with(
        Dict{String,Any}("device" => "tpu")
    ))
end

@testset "chat through the Engine" begin
    model  = Scripted()
    engine = S.Engine(config_with(Dict{String,Any}("device" => "cpu")))
    b      = engine.backends["local"]
    loader, loads = stand_ins("scripted" => model)
    b.loader = loader
    turn!(model, "Hello from the engine.")

    req    = S.ChatRequest(;
        model = "loc", messages = [S.Message(:user, "hi")], temperature = 0.0,
        max_output_tokens = 50
    )
    stream = S.chat(engine, req)
    msg    = S.collect_response(stream)
    @test S.text(msg) == "Hello from the engine."
    @test loads == [("scripted", :cpu)]

    S.shutdown!(b)
end

@testset "the HTTP API" begin
    model  = Scripted()
    engine = S.Engine(config_with(Dict{String,Any}("device" => "cpu")))
    engine.backends["local"].loader = stand_ins("scripted" => model)[1]
    h = S.serve(engine; host = "127.0.0.1", port = 0)
    try
        port = S.server_port(h)
        turn!(model, "Pong.")
        body = Dict(
            "model" => "loc", "max_tokens" => 20, "temperature" => 0,
            "messages" => [Dict("role" => "user", "content" => "ping")]
        )
        reply = raw_post(port, "/v1/chat/completions", body)
        @test startswith(reply, "HTTP/1.1 200")
        json = S.parse_json(split(reply, "\r\n\r\n"; limit = 2)[2])
        @test json["choices"][1]["message"]["content"] == "Pong."
        @test json["choices"][1]["finish_reason"] == "stop"
        @test json["usage"]["completion_tokens"] == length(encode(tok, "Pong."))

        turn!(model, "Streamed.")
        body["stream"] = true
        reply = raw_post(port, "/v1/chat/completions", body)
        @test startswith(reply, "HTTP/1.1 200")
        @test occursin("text/event-stream", reply)
        chunks = [
            S.parse_json(m.captures[1]) for
            m in eachmatch(r"data: (\{.*\})\r?\n", reply)
        ]
        streamed = join(
            get(c["choices"][1]["delta"], "content", "") for c in chunks
        )
        @test streamed == "Streamed."
        @test occursin("data: [DONE]", reply)

        # a model that fails is an error response, and the server goes on
        reply = raw_post(port, "/v1/chat/completions", merge(body,
            Dict("model" => "nonexistent", "stream" => false)))
        @test occursin(r"^HTTP/1.1 4\d\d", reply)
        turn!(model, "Again.")
        reply = raw_post(port, "/v1/chat/completions", merge(
            body, Dict("stream" => false)
        ))
        @test occursin("Again.", reply)
    finally
        close(h)
        S.shutdown!(engine.backends["local"])
    end
end
