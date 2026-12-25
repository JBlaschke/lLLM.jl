# The command line of `lllm`. The contract is docs/protocol.md, section 7.

const _USAGE = """
usage: lllm serve [--connect PATH] [--device auto|metal|cpu] [--memory-gb N]
                  [--max-context N] [--models-dir DIR]
       lllm models [--json] [--models-dir DIR] [--max-context N]
       lllm --version
"""

struct _Command
    name::String                        # serve | models | version | help
    device::String
    memory_gb::Float64
    max_context::Union{Nothing,Int}
    models_dir::Union{Nothing,String}
    json::Bool
    connect::Union{Nothing,String}
end

const _SERVE_OPTIONS  = ("--connect", "--device", "--memory-gb",
    "--max-context", "--models-dir")
const _MODELS_OPTIONS = ("--json", "--models-dir", "--max-context")

function _positive_int(key, text)
    n = tryparse(Int, text)
    (n === nothing || n < 1) && throw(ArgumentError(
        "`$key` needs a positive integer, got `$text`"
    ))
    return n
end

function _positive_float(key, text)
    x = tryparse(Float64, text)
    (x === nothing || !isfinite(x) || x <= 0) && throw(ArgumentError(
        "`$key` needs a positive number, got `$text`"
    ))
    return x
end

# `args` to a `_Command`; an `ArgumentError` says what is wrong.
function _parse_args(args)
    isempty(args) && throw(ArgumentError("no command"))
    name = String(args[1])
    name in ("--version", "-V") && return _Command(
        "version", "auto", 8.0, nothing, nothing, false, nothing
    )
    name in ("--help", "-h", "help") && return _Command(
        "help", "auto", 8.0, nothing, nothing, false, nothing
    )
    allowed = name == "serve" ? _SERVE_OPTIONS :
        name == "models" ? _MODELS_OPTIONS :
        throw(ArgumentError("unknown command `$name`"))
    device      = "auto"
    memory_gb   = 8.0
    max_context = nothing
    models_dir  = nothing
    json        = false
    connect     = nothing
    i = 2
    while i <= length(args)
        arg = String(args[i])
        startswith(arg, "--") || throw(ArgumentError(
            "unexpected argument `$arg`"
        ))
        key, eq, value = _partition(arg, "=")
        key in allowed || throw(ArgumentError(
            "unknown option `$key` for `$name`"
        ))
        if key == "--json"
            isempty(eq) || throw(ArgumentError("`--json` takes no value"))
            json = true
        else
            if isempty(eq)
                i += 1
                i <= length(args) || throw(ArgumentError(
                    "`$key` needs a value"
                ))
                value = String(args[i])
            end
            if key == "--connect"
                isempty(value) && throw(ArgumentError(
                    "`--connect` needs a path"
                ))
                connect = String(value)
            elseif key == "--device"
                value in ("auto", "metal", "cpu") || throw(ArgumentError(
                    "`--device` must be auto, metal or cpu, got `$value`"
                ))
                device = String(value)
            elseif key == "--memory-gb"
                memory_gb = _positive_float(key, value)
            elseif key == "--max-context"
                max_context = _positive_int(key, value)
            else
                models_dir = String(value)
            end
        end
        i += 1
    end
    return _Command(
        name, device, memory_gb, max_context, models_dir, json, connect
    )
end

function _partition(s::AbstractString, sep::AbstractString)
    r = findfirst(sep, s)
    r === nothing && return (String(s), "", "")
    before = s[1:prevind(s, first(r))]
    after  = s[nextind(s, last(r)):end]
    return (String(before), String(sep), String(after))
end

# A standard output that nothing but the protocol writes to. The original
# descriptor is kept for the protocol (the returned stream), and both the
# C-level descriptor 1 and Julia's `stdout` are pointed at standard error,
# so that what Julia, Metal.jl or the compiler print cannot reach the
# client. Call it before loading anything else.
function _claim_stdout()
    fd = ccall(:dup, Cint, (Cint,), 1)
    fd < 0 && error("cannot duplicate standard output")
    ccall(:dup2, Cint, (Cint, Cint), 2, 1) < 0 && error(
        "cannot redirect standard output"
    )
    redirect_stdout(stderr)
    return Base.fdio(fd, true)
end

function _list_models(cmd::_Command, output::IO)
    cache = something(cmd.models_dir, hf_cache_dir())
    names = list_models(cache)
    if cmd.json
        entries = [
            _obj(
                "name"           => name,
                "context_window" => _context_window(
                    cache, cmd.max_context, name
                )
            ) for name in names
        ]
        print(output, _wire(_obj("models" => entries)))
    else
        foreach(name -> println(output, name), names)
    end
    return 0
end

"""
    main(args; input = stdin, output = stdout, gpu_bytes = nothing,
        loader = nothing, interval = 1.0) -> Int

The `lllm` command (`docs/protocol.md`, section 7): `serve`, `models
[--json]` and `--version`. Returns the exit code: 0 on success, 2 for a
wrong command line (the message goes to standard error), 1 for any other
failure. `serve` reads requests from `input` and writes to `output`, which
nothing else may write to; `app/lllm.jl` makes sure of that. `gpu_bytes`
and `loader` are those of `serve`; `interval` is that of `serve_connect`.
"""
function main(
            args; input::IO = stdin, output::IO = stdout,
            gpu_bytes = nothing, loader = nothing, interval = 1.0
        )
    cmd = try
        _parse_args(args)
    catch err
        err isa ArgumentError || rethrow()
        println(stderr, "lllm: ", err.msg)
        print(stderr, _USAGE)
        return 2
    end
    try
        if cmd.name == "version"
            println(output, "lllm ", _version())
        elseif cmd.name == "help"
            print(output, _USAGE)
        elseif cmd.name == "models"
            _list_models(cmd, output)
        else
            options = (
                device      = cmd.device,
                memory_gb   = cmd.memory_gb,
                max_context = cmd.max_context,
                models_dir  = something(cmd.models_dir, hf_cache_dir()),
                loader, gpu_bytes
            )
            if cmd.connect === nothing
                serve(input, output; options...)
            else
                serve_connect(cmd.connect; interval, options...)
            end
        end
        flush(output)
        return 0
    catch err
        err isa InterruptException && return 1
        println(stderr, "lllm: ", sprint(showerror, err))
        return 1
    end
end
