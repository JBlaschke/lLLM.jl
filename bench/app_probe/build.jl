# Build the probe as an application, as sllm is built (incremental = false,
# filter_stdlibs = true, a precompile execution file).
#
#     julia --project=bench/app_probe/build bench/app_probe/build.jl \
#         <output dir> [incremental] [nofilter]
#
# The app goes to <output dir>/MetalAppProbe (bin/MetalAppProbe).
using PackageCompiler

dir         = @__DIR__
out         = abspath(ARGS[1], "MetalAppProbe")
incremental = "incremental" in ARGS
filter      = !("nofilter" in ARGS)

create_app(
    dir, out;
    precompile_execution_file = joinpath(dir, "precompile_app.jl"),
    incremental, filter_stdlibs = filter, force = true
)
println("built ", out)
