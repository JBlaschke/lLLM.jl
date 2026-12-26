# Builds the relocatable `lllm` application:
#
#     julia --project=app/builder app/build.jl [<output dir>]
#
# The bundle is <output dir>/lllm (default app/build/lllm); bin/lllm is the
# launcher (launcher.sh), bin/lllm-bin the compiled executable. Needs about
# 16 GB of memory and several minutes; docs/app.md has the numbers.
using PackageCompiler

dir  = @__DIR__
root = abspath(isempty(ARGS) ? joinpath(dir, "build") : ARGS[1])
out  = joinpath(root, "lllm")

# PackageCompiler's default for arm64 is "generic", which made the decode
# rate at long context 6 % lower than `bin/lllm` (docs/measurements.md,
# section 9). The oldest Apple silicon core is the target, so that the
# bundle runs on every Mac that has a GPU Metal.jl supports.
cpu_target = get(ENV, "LLLM_CPU_TARGET", "apple-m1")

seconds = @elapsed create_app(
    dir, out;
    executables = ["lllm-bin" => "julia_main"],
    precompile_execution_file = joinpath(dir, "precompile_app.jl"),
    incremental = false, filter_stdlibs = true, force = true,
    cpu_target
)

launcher = joinpath(out, "bin", "lllm")
cp(joinpath(dir, "launcher.sh"), launcher; force = true)
chmod(launcher, 0o755)

# the licence of lLLM, when the repository has one
license = joinpath(dirname(dir), "LICENSE")
if isfile(license)
    mkpath(joinpath(out, "share", "licenses"))
    cp(license, joinpath(out, "share", "licenses", "lLLM"); force = true)
end

mib = parse(Int, split(read(`du -sk $out`, String))[1]) / 1024
println("built ", out)
println(
    "time ", round(seconds; digits = 0), " s, size ",
    round(mib; digits = 0), " MiB"
)
