# Makes the environment of the sLLM tests, test/env_sllm (its Project.toml and
# Manifest.toml are not committed):
#
#     julia test/env_sllm/setup.jl <path to sLLM.jl> [--metal]
#
# <path> is the directory of the sLLM package (the one with Project.toml,
# `sLLM.jl/` in the sLLM repository). lLLM and sLLM are developed from their
# directories; with --metal Metal.jl is added as well.
#
#     LLLM_SLLM=1 julia --project=test/env_sllm test/runtests.jl sllm

using Pkg

const HERE = @__DIR__
const ROOT = dirname(dirname(HERE))

function main(args)
    metal = "--metal" in args
    paths = filter(a -> !startswith(a, "--"), args)
    if length(paths) != 1
        println(stderr, "usage: julia test/env_sllm/setup.jl <path to sLLM.jl> [--metal]")
        exit(2)
    end
    sllm = abspath(paths[1])
    isfile(joinpath(sllm, "Project.toml")) || error("no Project.toml in $sllm")

    Pkg.activate(HERE)
    Pkg.develop([PackageSpec(path = ROOT), PackageSpec(path = sllm)])
    Pkg.add(["Test", "Sockets"])
    # sLLM's listener runs HTTP.jl 2.17's accept loop; with HTTP 2.18 it
    # serves no request, so the tests would hang.
    Pkg.add(name = "HTTP", version = "2.17.1")
    Pkg.pin("HTTP")
    metal && Pkg.add("Metal")
    Pkg.precompile()
    println("environment ready: $HERE")
    return nothing
end

main(ARGS)
