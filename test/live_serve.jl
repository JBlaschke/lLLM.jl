# `bin/lllm serve` as a child process with Qwen3-0.6B: the protocol end to
# end, on the GPU when app/ has Metal.jl working. The test process needs no
# Metal. Needs `julia --project=app -e 'using Pkg; Pkg.instantiate()'`.

Base.include(@__MODULE__, joinpath(@__DIR__, "serve_helpers.jl"))

const ROOT = dirname(@__DIR__)
# LLLM_BIN: another `lllm`, such as the bundle of app/build.jl
const BIN  = get(ENV, "LLLM_BIN", joinpath(ROOT, "bin", "lllm"))
const NAME = "Qwen/Qwen3-0.6B"

tok_of(name) = load_tokenizer(model_dir(name))

if !haskey(ENV, "LLLM_BIN") && !isfile(joinpath(ROOT, "app", "Manifest.toml"))
    @info "live_serve skipped: app/ is not instantiated"
elseif model_dir(NAME) === nothing
    @info "live_serve skipped: $NAME is not in the cache"
else
    errfile = tempname()
    proc    = open(pipeline(
        Cmd(`$BIN serve --memory-gb 4`); stderr = errfile
    ), "r+")
    c = attach(proc, proc, @async(wait(proc)))
    started = time()

    try
        ready = wait_line(l -> get(l, "event", "") == "ready", c; timeout = 120)
        @info "child ready" seconds = round(time() - started; digits = 1) ready
        @test ready["protocol"] == 1
        @test ready["device"] in ("metal", "cpu")

        chat = JSON.parsefile(joinpath(FIXTURES, "generate_cases_qwen3.json"))["chat"]
        messages = [
            system("You are a helpful assistant."),
            user("Explain what a hash table is.")
        ]
        greedy = (
            thinking = false, temperature = 0, max_tokens = 48,
            model = NAME
        )

        @testset "greedy text equals generate in this process" begin
            # a one-token run loads the model; its cache is freed after it
            lines = ask(c, generate_request(
                "load", [user("Hi")]; greedy..., max_tokens = 1
            ); timeout = 300)
            @test terminal(lines)["event"] == "end"
            r = terminal(ask(c, Dict("id" => "st0", "op" => "status")))
            @test r["loaded"] == [NAME]
            baseline = r["gpu_bytes"]
            @info "after the model is loaded" gpu_bytes = baseline

            lines = ask(c, generate_request(
                "g1", messages; greedy..., session = "s1"
            ); timeout = 120)
            last = terminal(lines)
            @test last["event"] == "end"
            @test last["finish"] == "length"
            @test last["usage"]["output_tokens"] == 48
            child_text = joined(lines, "text")

            model  = load_model(model_dir(NAME))
            tokens = encode(tok_of(NAME), render_prompt(
                :qwen3, [
                    ChatMessage(:system, "You are a helpful assistant."),
                    ChatMessage(:user, "Explain what a hash table is.")
                ]; thinking = false
            ))
            cpu = generate(
                Context(model), tok_of(NAME), tokens; max_tokens = 48
            )
            @test last["usage"]["prompt_tokens"] == length(tokens)
            same_as_cpu = child_text == cpu.text
            @info "child and CPU" same_as_cpu
            # the GPU may differ from the CPU by rounding; the recorded
            # tokens of live_metal_generate.jl are the other reference
            @test same_as_cpu || child_text == chat["text"]

            @testset "a tool call and its continuation" begin
                tools = [Dict{String,Any}(
                    "name" => "get_weather",
                    "description" => "Get the current weather of a city.",
                    "parameters" => JSON.parse("""{"type":"object",
                        "properties":{"city":{"type":"string"}},
                        "required":["city"]}""")
                )]
                first_turn = [
                    system("You are a helpful assistant. Use the tools."),
                    user("What is the weather in Paris right now? " *
                        "Call get_weather.")
                ]
                lines = ask(c, generate_request(
                    "t1", first_turn;
                    model = NAME, thinking = false, temperature = 0,
                    max_tokens = 200, tools, session = "s2"
                ); timeout = 120)
                @test terminal(lines)["finish"] == "tool_calls"
                calls = kind(lines, "tool_call")
                @test !isempty(calls)
                call = calls[1]
                @test call["name"] == "get_weather"
                @test haskey(JSON.parse(call["arguments"]), "city")
                second = vcat(first_turn, [
                    Dict{String,Any}(
                        "role" => "assistant", "content" => joined(lines, "text"),
                        "tool_calls" => [Dict(
                            "id" => cl["call_id"], "name" => cl["name"],
                            "arguments" => cl["arguments"]
                        ) for cl in calls]
                    )
                ], [
                    Dict{String,Any}(
                        "role" => "tool", "tool_call_id" => cl["call_id"],
                        "content" => "Sunny, 21 degrees."
                    ) for cl in calls
                ])
                lines = ask(c, generate_request(
                    "t2", second;
                    model = NAME, thinking = false, temperature = 0,
                    max_tokens = 100, tools, session = "s2"
                ); timeout = 120)
                usage = terminal(lines)["usage"]
                @test terminal(lines)["event"] == "end"
                @test usage["cached_tokens"] > 0
                @test usage["cached_tokens"] < usage["prompt_tokens"]
                @test !isempty(joined(lines, "text"))
            end

            @testset "cancel ends a long generation within a second" begin
                send(c, generate_request(
                    "long", [user("Write a very long story about a dragon.")];
                    model = NAME, thinking = false, temperature = 0.7,
                    max_tokens = 4000, session = "s3"
                ))
                wait_line(
                    l -> get(l, "id", "") == "long" && l["event"] == "text", c;
                    timeout = 120
                )
                t0 = time()
                send(c, Dict("id" => "cx", "op" => "cancel", "target" => "long"))
                lines = lines_of(c, "long"; timeout = 10)
                took = time() - t0
                @info "cancel" seconds = round(took; digits = 3)
                @test took < 1.0
                @test terminal(lines)["finish"] == "interrupted"
                @test terminal(lines)["usage"]["output_tokens"] < 4000
                @test !isempty(joined(lines, "text"))
            end

            @testset "memory comes back after release" begin
                before = terminal(ask(c, Dict("id" => "st1", "op" => "status")))
                @info "with three sessions" gpu_bytes = before["gpu_bytes"] cache_bytes =
                    before["cache_bytes"]
                @test before["sessions"] == 3
                for s in ("s1", "s2", "s3")
                    r = terminal(ask(c, Dict(
                        "id" => "rel$s", "op" => "release", "session" => s
                    )))
                    @test r["event"] == "result"
                end
                after = terminal(ask(c, Dict("id" => "st2", "op" => "status")))
                @test (after["sessions"], after["cache_bytes"]) == (0, 0)
                if baseline !== nothing
                    @info "after release" gpu_bytes = after["gpu_bytes"] baseline
                    @test abs(after["gpu_bytes"] - baseline) < 50 * 1024^2
                end
            end
        end

        @testset "the child ends with its input" begin
            close(proc.in)
            status = timedwait(() -> !process_running(proc), 5.0)
            @test status == :ok
            wait(proc)
            @test proc.exitcode == 0
            wait(c.reader)
            # nothing but protocol lines reached standard output
            @test isempty(c.bad)
            @test !isempty(c.lines)
        end
    finally
        process_running(proc) && kill(proc, Base.SIGKILL)
        if !isempty(c.bad)
            @info "lines on standard output that are not protocol" c.bad
        end
        rm(errfile; force = true)
    end

    @testset "version and models do not load Metal.jl" begin
        t = @elapsed v = read(`$BIN --version`, String)
        @test v == "lllm $(pkgversion(lLLM))\n"
        @info "lllm --version" seconds = round(t; digits = 2)
        t = @elapsed out = read(`$BIN models --json`, String)
        @info "lllm models --json" seconds = round(t; digits = 2)
        @test NAME in [m["name"] for m in JSON.parse(out)["models"]]
        @test count(==('\n'), out) == 1
    end

    # what a child of the compiled `sllm` inherits
    @testset "started with a compiled application's load path and depot" begin
        dir = mktempdir()
        cmd = addenv(
            `$BIN --version`,
            "JULIA_DEPOT_PATH" => dir, "JULIA_LOAD_PATH" => dir
        )
        @test read(cmd, String) == "lllm $(pkgversion(lLLM))\n"
        @test isempty(readdir(dir))
    end
end
