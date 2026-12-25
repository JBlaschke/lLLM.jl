# Run by PackageCompiler while it builds the app: the same code path as
# julia_main, on small sizes, so that library and kernel code is compiled.
using MetalAppProbe

ok = MetalAppProbe.main(["--small"])
println("precompile: main returned ", ok)
