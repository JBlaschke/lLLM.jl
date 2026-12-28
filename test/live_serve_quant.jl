# `bin/lllm serve` with a quantized Qwen3-0.6B: the model is quantized into
# a cache of its own (nothing is written to the Hugging Face cache), found
# there by name, and answers a turn with a tool call. On the GPU when app/
# has Metal.jl working (docs/architecture.md, section 20).

Base.include(@__MODULE__, joinpath(@__DIR__, "serve_helpers.jl"))

const ROOT = dirname(@__DIR__)
const BIN  = get(ENV, "LLLM_BIN", joinpath(ROOT, "bin", "lllm"))
const NAME = "Qwen/Qwen3-0.6B"

function common_prefix(a, b)
    n = 0
    for (x, y) in zip(a, b)
        x == y || break
        n += 1
    end
    return n
end

if !haskey(ENV, "LLLM_BIN") && !isfile(joinpath(ROOT, "app", "Manifest.toml"))
    @info "live_serve_quant skipped: app/ is not instantiated"
elseif model_dir(NAME) === nothing
    @info "live_serve_quant skipped: $NAME is not in the cache"
else
    cache = mktempdir()
    repo  = dirname(dirname(model_dir(NAME)))
    symlink(repo, joinpath(cache, basename(repo)))
    seconds = @elapsed dir = quantize_model(NAME; cache)
    qname   = NAME * "-q" * string(lLLM.DEFAULT_BITS)
    @info "quantized" qname seconds = round(seconds; digits = 1)
    @test model_dir(qname; cache) == dir

    errfile = tempname()
    proc    = open(pipeline(
        Cmd(`$BIN serve --memory-gb 4 --models-dir $cache`); stderr = errfile
    ), "r+")
    c = attach(proc, proc, @async(wait(proc)))

    try
        ready = wait_line(l -> get(l, "event", "") == "ready", c; timeout = 120)
        @test ready["protocol"] == 1
        listed = terminal(ask(c, Dict("id" => "m0", "op" => "models")))
        @test qname in [m["name"] for m in listed["models"]]

        @testset "greedy text is close to generate in this process" begin
            lines = ask(c, generate_request(
                "g1", [
                    system("You are a helpful assistant."),
                    user("Explain what a hash table is.")
                ];
                model = qname, thinking = false, temperature = 0,
                max_tokens = 48, session = "s1"
            ); timeout = 300)
            last = terminal(lines)
            @test last["event"] == "end"
            @test last["usage"]["output_tokens"] == 48
            child_text = joined(lines, "text")

            r = terminal(ask(c, Dict("id" => "st0", "op" => "status")))
            @test r["loaded"] == [qname]
            @info "quantized model and one session" gpu_bytes = r["gpu_bytes"]
            # the 16-bit weights alone are 1.4 GiB
            r["gpu_bytes"] === nothing || @test r["gpu_bytes"] < 1024^3

            tok    = load_tokenizer(dir)
            tokens = encode(tok, render_prompt(
                :qwen3, [
                    ChatMessage(:system, "You are a helpful assistant."),
                    ChatMessage(:user, "Explain what a hash table is.")
                ]; thinking = false
            ))
            cpu = generate(Context(load_model(dir)), tok, tokens; max_tokens = 48)
            @test last["usage"]["prompt_tokens"] == length(tokens)
            same = common_prefix(child_text, cpu.text)
            @info "child and CPU" same_as_cpu = child_text == cpu.text same
            # the GPU expands the weights to Float16 for the prompt, so a
            # close choice may go the other way late in the text
            @test same >= 20
        end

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
                model = qname, thinking = false, temperature = 0,
                max_tokens = 200, tools, session = "s2"
            ); timeout = 120)
            @test terminal(lines)["finish"] == "tool_calls"
            calls = kind(lines, "tool_call")
            @test !isempty(calls)
            @test calls[1]["name"] == "get_weather"
            @test haskey(JSON.parse(calls[1]["arguments"]), "city")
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
                model = qname, thinking = false, temperature = 0,
                max_tokens = 100, tools, session = "s2"
            ); timeout = 120)
            usage = terminal(lines)["usage"]
            @test terminal(lines)["event"] == "end"
            @test usage["cached_tokens"] > 0
            @test !isempty(joined(lines, "text"))
        end

        @testset "the child ends with its input" begin
            close(proc.in)
            @test timedwait(() -> !process_running(proc), 5.0) == :ok
            wait(proc)
            @test proc.exitcode == 0
            wait(c.reader)
            @test isempty(c.bad)
        end
    finally
        process_running(proc) && kill(proc, Base.SIGKILL)
        if !isempty(c.bad)
            @info "lines on standard output that are not protocol" c.bad
        end
        rm(errfile; force = true)
        rm(cache; recursive = true, force = true)
    end
end
