# Ask a model a question, on the CPU reference implementation or the GPU.
#
#     julia --project=. bench/chat.jl "What is the capital of France?"
#     julia --project=. bench/chat.jl --no-think "Name three colours."
#     julia --project=. bench/chat.jl --chat "Hello"      # more lines: stdin
#     julia --project=bench bench/chat.jl --device metal "Hello"   # the GPU
#
# Options: --model NAME (default Qwen/Qwen3-0.6B), --device cpu|metal
# (default cpu; metal loads Metal.jl and needs --project=bench), --system TEXT,
# --no-think, --max-tokens N (default 512), --temperature X, --seed N,
# --chat. The sampling parameters are the model's recommended ones
# (generation_config.json) unless --temperature changes the temperature
# (0 is greedy). Reasoning is shown dimmed (or after "[reasoning]" when the
# output is not a terminal), the answer plain.

using lLLM
using Random

struct Options
    model::String
    device::Symbol
    system::String
    think::Bool
    max_tokens::Int
    temperature::Union{Nothing, Float64}
    seed::Union{Nothing, Int}
    chat::Bool
    question::String
end

function parse_options(args)
    opts = Dict{Symbol, Any}(
        :model => "Qwen/Qwen3-0.6B", :device => :cpu, :system => "",
        :think => true,
        :max_tokens => 512, :temperature => nothing, :seed => nothing,
        :chat => false, :question => ""
    )
    i = 1
    value() = (i += 1; i <= length(args) ? args[i] : error("missing value"))
    while i <= length(args)
        a = args[i]
        if a == "--model"
            opts[:model] = value()
        elseif a == "--device"
            opts[:device] = Symbol(value())
            opts[:device] in (:cpu, :metal) ||
                error("--device is cpu or metal")
        elseif a == "--system"
            opts[:system] = value()
        elseif a == "--no-think"
            opts[:think] = false
        elseif a == "--max-tokens"
            opts[:max_tokens] = parse(Int, value())
        elseif a == "--temperature"
            opts[:temperature] = parse(Float64, value())
        elseif a == "--seed"
            opts[:seed] = parse(Int, value())
        elseif a == "--chat"
            opts[:chat] = true
        elseif startswith(a, "--")
            error("unknown option $a")
        else
            opts[:question] = a
        end
        i += 1
    end
    return Options(
        opts[:model], opts[:device], opts[:system], opts[:think],
        opts[:max_tokens],
        opts[:temperature], opts[:seed], opts[:chat], opts[:question]
    )
end

# Shows the events of the parser: reasoning dimmed, the answer plain.
mutable struct Display
    tty::Bool
    kind::Symbol
end

function show_event(d::Display, e::lLLM.ParseEvent)
    if e isa ToolCallEvent
        println("\n[tool call] ", e.call.name, " ", e.call.arguments)
        d.kind = :tool
        return
    end
    kind = e isa ReasoningEvent ? :reasoning : :text
    if kind != d.kind
        if d.tty
            print(kind == :reasoning ? "\e[2m" : "\e[0m")
        elseif kind == :reasoning
            print("[reasoning]\n")
        elseif d.kind == :reasoning
            print("\n[answer]\n")
        end
        d.kind = kind
    end
    print(e.text)
    flush(stdout)
end

# One turn: generate the answer to `messages` and return the assistant
# message (what the parser made of it).
function answer(ctx, tok, messages, opts, sampling, rng)
    prompt  = render_prompt(:qwen3, messages; thinking = opts.think)
    ids     = encode(tok, prompt)
    parser  = StreamParser(:qwen3)
    display = Display(stdout isa Base.TTY, :none)
    reasoning = String[]
    content   = String[]
    calls     = ToolCall[]
    function take(events)
        for e in events
            show_event(display, e)
            e isa ReasoningEvent && push!(reasoning, e.text)
            e isa TextEvent && push!(content, e.text)
            e isa ToolCallEvent && push!(calls, e.call)
        end
    end
    r = generate(
        ctx, tok, ids;
        max_tokens = opts.max_tokens, sampling, rng,
        on_text = piece -> take(feed!(parser, piece))
    )
    take(finish!(parser))
    display.tty && print("\e[0m")
    println()

    n = length(r.tokens)
    println(
        "\n[", r.finish, "] prompt ", r.prompt_tokens, " tokens (",
        r.cached_tokens, " cached), generated ", n, " tokens"
    )
    prefill_rate = (r.prompt_tokens - r.cached_tokens) / r.prefill_seconds
    println(
        "prefill ", round(r.prefill_seconds; digits = 2), " s (",
        round(prefill_rate; digits = 1), " tokens/s), decode ",
        round(r.decode_seconds; digits = 2), " s (",
        round(n / r.decode_seconds; digits = 1), " tokens/s)"
    )
    return ChatMessage(
        :assistant, join(content);
        reasoning = join(reasoning), tool_calls = calls
    )
end

function main(args)
    opts = parse_options(args)
    dir  = model_dir(opts.model)
    dir === nothing && error("model $(opts.model) is not in the cache")
    t0    = time()
    model = load_model(dir; device = opts.device)
    tok   = load_tokenizer(dir)
    println("loaded ", opts.model, " in ", round(time() - t0; digits = 1), " s")

    sampling = model.config.sampling
    if opts.temperature !== nothing
        sampling = SamplingParams(
            temperature = opts.temperature, top_k = sampling.top_k,
            top_p = sampling.top_p, min_p = sampling.min_p
        )
    end
    rng = opts.seed === nothing ? Random.default_rng() : Xoshiro(opts.seed)

    messages = ChatMessage[]
    isempty(opts.system) || push!(messages, ChatMessage(:system, opts.system))
    ctx      = Context(model)
    question = opts.question
    while true
        if isempty(question)
            opts.chat || error("no question; see the top of bench/chat.jl")
            print("> ")
            eof(stdin) && break
            question = strip(readline())
            isempty(question) && break
        end
        push!(messages, ChatMessage(:user, question))
        push!(messages, answer(ctx, tok, messages, opts, sampling, rng))
        opts.chat || break
        question = ""
    end
end

# Metal is loaded only when asked for, so `main` must run in a newer world.
i = findfirst(==("--device"), ARGS)
if i !== nothing && get(ARGS, i + 1, "") == "metal"
    Core.eval(Main, :(using Metal))
end
Base.invokelatest(main, ARGS)
