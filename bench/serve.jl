# Speed of `bin/lllm serve` against `bench/decode.jl`: time to `ready`, time to
# the first piece of text after the model is loaded and from a cold server,
# and the decode rate of a greedy 256-token answer seen at the pipe.
#
#     julia --project=bench bench/serve.jl [--model NAME] [--runs N]
#
# Starts one `bin/lllm serve` child and stops it at the end. Prints one line,
# for pasting into docs/measurements.md. Needs Metal.jl 1.13 in app/.

using JSON
using lLLM

function option(name, default)
    i = findfirst(==(name), ARGS)
    return i === nothing ? default : ARGS[i + 1]
end

function main()
    name = option("--model", "Qwen/Qwen3-0.6B")
    runs = parse(Int, option("--runs", "5"))
    model_dir(name) === nothing && error("model $name is not in the cache")
    bin  = joinpath(dirname(@__DIR__), "bin", "lllm")

    t0   = time()
    proc = open(Cmd(`$bin serve --memory-gb 8`), "r+")
    function line()
        text = readline(proc)
        isempty(text) && error("the server ended")
        return JSON.parse(text)
    end
    send(obj) = (write(proc, JSON.json(obj) * "\n"); flush(proc))

    try
        ready = line()
        ready["event"] == "ready" || error("no ready: $ready")
        to_ready = time() - t0

        story  = "The quick brown fox jumps over the lazy dog near the river bank. "
        text   = "Write a long story about a fox. " * story^12 *
            "Continue the story."
        function run(id, n)
            send(Dict(
                "id" => id, "op" => "generate", "model" => name,
                "messages" => [Dict("role" => "user", "content" => text)],
                "thinking" => false, "temperature" => 0, "max_tokens" => n
            ))
            t      = time()
            first  = nothing
            tfirst = nothing
            while true
                l = line()
                if l["event"] == "text" && first === nothing
                    first  = time()
                    tfirst = first - t
                elseif l["event"] == "end"
                    return (
                        first = tfirst, t_first = first,
                        done = time(), tokens = l["usage"]["output_tokens"]
                    )
                elseif l["event"] == "error"
                    error(l["message"])
                end
            end
        end
        function status()
            send(Dict("id" => "st", "op" => "status"))
            l = line()
            while get(l, "id", "") != "st"
                l = line()
            end
            return l
        end

        cold  = run("cold", 8)
        warm  = run("warm", 8)
        best  = 0.0
        count = 0
        for i in 1:runs
            r = run("r$i", 256)
            rate = (r.tokens - 1) / (r.done - r.t_first)
            if rate > best
                best  = rate
                count = r.tokens
            end
        end
        st = status()
        up = strip(read(`uptime`, String))
        println(
            name, ": ready ", round(to_ready; digits = 1), " s, first piece ",
            "cold ", round(cold.first; digits = 1), " s and warm ",
            round(warm.first; digits = 2), " s, decode ", round(best; digits = 1),
            " tok/s (", count, " tokens), gpu_bytes ", st["gpu_bytes"],
            " (", round(st["gpu_bytes"] / 2^30; digits = 2), " GiB); ", up
        )
    finally
        close(proc.in)
        timedwait(() -> !process_running(proc), 10.0)
        process_running(proc) && kill(proc, Base.SIGKILL)
    end
end

main()
