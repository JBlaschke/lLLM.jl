# Checks a built `lllm`, with no GPU and no downloaded model:
#
#     julia --project=. app/smoke.jl <bundle>/bin/lllm
#
# It starts the command from a directory that is not the repository, with
# HOME and JULIA_DEPOT_PATH pointing at empty directories, and checks that
# they are still empty at the end. Exits 0 when every check passed.

using Test
using lLLM
using lLLM: JSON

include(joinpath(@__DIR__, "fixture.jl"))

length(ARGS) == 1 || error("usage: smoke.jl <path to lllm>")
const BIN   = abspath(ARGS[1])
const ROOT  = dirname(@__DIR__)
const SCRATCH = mktempdir()
const HOME  = mkpath(joinpath(SCRATCH, "home"))
const DEPOT = mkpath(joinpath(SCRATCH, "depot"))
const CWD   = mkpath(joinpath(SCRATCH, "cwd"))
const EMPTY = mkpath(joinpath(SCRATCH, "empty-cache"))

isfile(BIN) || error("no such file: $BIN")

function command(args...)
    cmd = Cmd(`$BIN $args`; dir = CWD)
    return addenv(cmd, "HOME" => HOME, "JULIA_DEPOT_PATH" => DEPOT)
end

# stdout, stderr and the exit code of one run
function capture(args...)
    out = IOBuffer()
    err = IOBuffer()
    proc = run(pipeline(
        ignorestatus(command(args...)); stdout = out, stderr = err
    ))
    return String(take!(out)), String(take!(err)), proc.exitcode
end

# the lines that a `serve` child writes, and a way to ask it things
mutable struct Child
    proc::Base.Process
    lines::Vector{Any}
    bad::Vector{String}
    reader::Task
end

function start_serve(args...)
    proc = open(command("serve", args...), "r+")
    child = Child(proc, Any[], String[], @async nothing)
    child.reader = @async for line in eachline(proc)
        value = try
            JSON.parse(line)
        catch
            nothing
        end
        value isa AbstractDict ? push!(child.lines, value) : push!(
            child.bad, line
        )
    end
    return child
end

function wait_for(f, child::Child; timeout = 120.0)
    t0 = time()
    while time() - t0 < timeout
        i = findfirst(f, child.lines)
        i === nothing || return child.lines[i]
        sleep(0.01)
    end
    error("timeout; lines so far: $(child.lines)")
end

function send(child::Child, obj)
    write(child.proc, JSON.json(obj) * "\n")
    flush(child.proc)
end

function ask(child::Child, obj; timeout = 120.0)
    send(child, obj)
    id = obj["id"]
    wait_for(
        l -> get(l, "id", nothing) == id &&
            l["event"] in ("result", "end", "error"),
        child; timeout
    )
    return [l for l in child.lines if get(l, "id", nothing) == id]
end

# a child that does not end after its input is closed is killed
function finish(child::Child; timeout = 30.0)
    status = timedwait(() -> !process_running(child.proc), timeout)
    if status != :ok
        kill(child.proc, Base.SIGKILL)
        wait(child.proc)
    end
    wait(child.reader)
    return status == :ok ? child.proc.exitcode : -1
end

model = write_model(
    joinpath(SCRATCH, "model");
    tokenizer = joinpath(ROOT, "test", "fixtures", "tiny-tokenizer")
)

@testset "lllm smoke: $BIN" begin
    @testset "--version" begin
        out, _, code = capture("--version")
        @test code == 0
        @test out == "lllm $(pkgversion(lLLM))\n"
    end

    @testset "models --json on an empty directory" begin
        out, _, code = capture("models", "--json", "--models-dir", EMPTY)
        @test code == 0
        @test JSON.parse(out) == Dict("models" => [])
        @test count(==('\n'), out) == 1
    end

    @testset "a wrong command line" begin
        out, err, code = capture("serve", "--no-such-option")
        @test code == 2
        @test isempty(out)
        @test occursin("--no-such-option", err)
        _, _, code = capture()
        @test code == 2
    end

    @testset "serve --device cpu on a model directory" begin
        child = start_serve("--device", "cpu", "--models-dir", EMPTY)
        ready = wait_for(l -> get(l, "event", "") == "ready", child)
        @test ready["protocol"] == 1
        @test ready["device"] == "cpu"
        @test ready["version"] == string(pkgversion(lLLM))

        lines = ask(child, Dict(
            "id"          => "g1",
            "op"          => "generate",
            "model"       => model,
            "messages"    => [Dict("role" => "user", "content" => "Hello")],
            "thinking"    => false,
            "temperature" => 0,
            "max_tokens"  => 8,
            "session"     => "s1"
        ))
        @test lines[1]["event"] == "start"
        @test lines[end]["event"] == "end"
        @test lines[end]["usage"]["output_tokens"] >= 1

        status = ask(child, Dict("id" => "st", "op" => "status"))[end]
        @test status["device"] == "cpu"
        @test status["loaded"] == [model]
        @test status["gpu_bytes"] === nothing

        @test ask(child, Dict(
            "id" => "r", "op" => "release", "session" => "s1"
        ))[end]["event"] == "result"
        down = ask(child, Dict("id" => "sd", "op" => "shutdown"))
        @test down[end]["event"] == "result"
        @test finish(child) == 0
        @test isempty(child.bad)
    end

    @testset "HOME and the depot stay empty" begin
        @test isempty(readdir(HOME))
        @test isempty(readdir(DEPOT))
    end
end

rm(SCRATCH; recursive = true, force = true)
