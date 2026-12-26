# `bin/lllm serve --connect PATH` as a child with Qwen3-0.6B: the test
# listens on a socket, as a client would; the connection is closed and the
# next one finds the model still loaded. Needs `app/` instantiated.

Base.include(@__MODULE__, joinpath(@__DIR__, "serve_helpers.jl"))
using Sockets

const ROOT = dirname(@__DIR__)
# LLLM_BIN: another `lllm`, such as the bundle of app/build.jl
const BIN  = get(ENV, "LLLM_BIN", joinpath(ROOT, "bin", "lllm"))
const NAME = "Qwen/Qwen3-0.6B"

function spawn(path, errfile)
    cmd = pipeline(
        Cmd(`$BIN serve --connect $path --memory-gb 4`);
        stdin = devnull, stdout = devnull, stderr = errfile
    )
    return run(cmd; wait = false)
end

function accept_within(listener, seconds)
    t = @async accept(listener)
    timedwait(() -> istaskdone(t), seconds) == :ok || error("nobody connected")
    return fetch(t)
end

# Seconds from sending a short greedy request to its first piece of text.
function first_piece(c, id)
    t0 = time()
    send(c, generate_request(
        id, [user("Say hello in five words.")];
        model = NAME, thinking = false, temperature = 0, max_tokens = 16
    ))
    wait_line(c; timeout = 300) do l
        get(l, "id", "") == id && l["event"] == "text"
    end
    took = time() - t0
    lines = lines_of(c, id; timeout = 60)
    @test terminal(lines)["event"] == "end"
    return took
end

if !haskey(ENV, "LLLM_BIN") && !isfile(joinpath(ROOT, "app", "Manifest.toml"))
    @info "live_serve_connect skipped: app/ is not instantiated"
elseif model_dir(NAME) === nothing
    @info "live_serve_connect skipped: $NAME is not in the cache"
else
    mktempdir() do dir
        path = joinpath(dir, "l.sock")
        @assert ncodeunits(path) < 100
        errfile  = joinpath(dir, "err.txt")
        listener = Sockets.listen(path)
        proc     = spawn(path, errfile)
        try
            @testset "connect, reconnect without loading again, shutdown" begin
                sock = accept_within(listener, 120)
                c = attach(sock, sock, @async(wait(proc)))
                ready = wait_line(l -> get(l, "event", "") == "ready", c)
                @test ready["protocol"] == 1
                @test ready["pid"] == getpid(proc)
                cold = first_piece(c, "cold")
                st = terminal(ask(c, Dict("id" => "st", "op" => "status")))
                @test st["loaded"] == [NAME]
                @info "first connection" cold_first_piece = round(cold; digits = 2)

                close(sock)
                wait(c.reader)
                sock2 = accept_within(listener, 30)
                c2 = attach(sock2, sock2, @async(wait(proc)))
                ready = wait_line(l -> get(l, "event", "") == "ready", c2)
                @test ready["pid"] == getpid(proc)
                st = terminal(ask(c2, Dict("id" => "st", "op" => "status")))
                @test st["loaded"] == [NAME]
                @test st["sessions"] == 0
                warm = first_piece(c2, "warm")
                @info "second connection" warm_first_piece = round(warm; digits = 2)
                @test warm < cold

                terminal(ask(c2, Dict("id" => "bye", "op" => "shutdown")))
                @test timedwait(() -> !process_running(proc), 5.0) == :ok
                wait(proc)
                @test proc.exitcode == 0
                @test isempty(c.bad) && isempty(c2.bad)
            end
        finally
            process_running(proc) && kill(proc, Base.SIGKILL)
        end

        @testset "SIGTERM ends the process" begin
            proc2 = spawn(path, errfile)
            try
                sock = accept_within(listener, 120)
                c = attach(sock, sock, @async(wait(proc2)))
                wait_line(l -> get(l, "event", "") == "ready", c)
                kill(proc2, Base.SIGTERM)
                @test timedwait(() -> !process_running(proc2), 10.0) == :ok
                wait(proc2)
                @info "after SIGTERM" exitcode = proc2.exitcode termsignal =
                    proc2.termsignal
                @test !process_running(proc2)
            finally
                process_running(proc2) && kill(proc2, Base.SIGKILL)
            end
        end
        close(listener)
    end
end
