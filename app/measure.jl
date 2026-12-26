# Times an `lllm` from a cold start, for docs/measurements.md, section 9:
#
#     julia --project=. app/measure.jl <lllm> [<model> [<runs>]]
#
# Per run: `--version` and `models --json` wall time, then one `serve`
# child (GPU, the model from the Hugging Face cache) from its start to
# `ready`, and two generations: a short prompt and a prompt above 1024
# tokens, each to its first piece and to its end, with the decode rate after
# the first piece. `uptime` is printed beside every run.

using lLLM
using lLLM: JSON

length(ARGS) >= 1 || error("usage: measure.jl <lllm> [<model> [<runs>]]")
const BIN   = abspath(ARGS[1])
const MODEL = length(ARGS) >= 2 ? ARGS[2] : "Qwen/Qwen3-0.6B"
const RUNS  = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 3

uptime() = strip(split(read(`uptime`, String), "load averages:")[end])

wall(cmd) = @elapsed read(cmd, String)

function long_text(n)
    tok  = load_tokenizer(model_dir(MODEL))
    text = ""
    while length(encode(tok, text)) < n
        text *= "The quick brown fox jumps over the lazy dog, then it rests. "
    end
    return text
end

# one generation: seconds to the first piece, to the end, the numbers
function generate!(proc, lines, id, prompt; max_tokens = 64)
    request = Dict(
        "id" => id, "op" => "generate", "model" => MODEL,
        "messages" => [Dict("role" => "user", "content" => prompt)],
        "thinking" => false, "temperature" => 0, "max_tokens" => max_tokens
    )
    t0 = time()
    write(proc, JSON.json(request) * "\n")
    flush(proc)
    first = nothing
    while true
        line = readline(proc)
        value = JSON.parse(line)
        get(value, "id", nothing) == id || continue
        if first === nothing && value["event"] in ("text", "reasoning")
            first = time() - t0
        end
        if value["event"] in ("end", "error")
            value["event"] == "error" && error(line)
            total  = time() - t0
            tokens = value["usage"]["output_tokens"]
            return (
                first = first, total = total, tokens = tokens,
                rate = (tokens - 1) / (total - first),
                prompt = value["usage"]["prompt_tokens"]
            )
        end
    end
end

round2(x) = round(x; digits = 2)

function one_run(long)
    row = Dict{String, Any}()
    row["version_s"] = round2(wall(`$BIN --version`))
    row["models_s"]  = round2(wall(`$BIN models --json`))
    t0   = time()
    proc = open(`$BIN serve --memory-gb 8`, "r+")
    ready = JSON.parse(readline(proc))
    row["ready_s"] = round2(time() - t0)
    row["device"]  = ready["device"]
    for (name, prompt) in (("short", "Say hello."), ("long", long))
        r = generate!(proc, nothing, name, prompt)
        row["$name prompt"]  = r.prompt
        row["$name first_s"] = round2(r.first)
        row["$name end_s"]   = round2(r.total)
        row["$name tok/s"]   = round(r.rate; digits = 1)
    end
    r = generate!(proc, nothing, "again", "Say hello.")
    row["again first_s"] = round2(r.first)
    write(proc, """{"id":"bye","op":"shutdown"}\n""")
    flush(proc)
    status = timedwait(() -> !process_running(proc), 30.0)
    status == :ok || (kill(proc, Base.SIGKILL); wait(proc))
    return row
end

println("lllm: ", BIN)
println("model: ", MODEL)
long = long_text(1100)
for i in 1:RUNS
    row = one_run(long)
    println("run $i, uptime: ", uptime())
    for k in sort!(collect(keys(row)))
        println("    ", k, " = ", row[k])
    end
end
