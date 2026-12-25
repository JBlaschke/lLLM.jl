# Feasibility probe behind section 1 of docs/plan.md: the library's matrix
# products, and a matrix-vector kernel written in Julia, which is what a
# pure-Julia engine would build on (and extend to quantized weights).
#
# Needs Metal.jl 1.13 or later, in an environment of its own:
#
#     julia --project=@lllm-probe -e 'using Pkg; Pkg.add(name = "Metal", version = "1.13")'
#     julia -t 10 --project=@lllm-probe bench/feasibility_probe.jl
using Metal, LinearAlgebra, Printf
using Base.ScopedValues

Metal.versioninfo()
println()

best(f, n) = minimum(@elapsed(f()) for _ in 1:n)

# y[i] = dot(Wt[:, i], x): the weights of one output are contiguous.
function dot_rows!(y, Wt, x)
    i = thread_position_in_grid().x
    n = size(Wt, 1) % UInt32
    if i <= length(y)
        a = 0f0
        b = 0f0
        c = 0f0
        d = 0f0
        k = UInt32(1)
        @inbounds while k + UInt32(3) <= n
            a += Float32(Wt[k, i])             * Float32(x[k])
            b += Float32(Wt[k + UInt32(1), i]) * Float32(x[k + UInt32(1)])
            c += Float32(Wt[k + UInt32(2), i]) * Float32(x[k + UInt32(2)])
            d += Float32(Wt[k + UInt32(3), i]) * Float32(x[k + UInt32(3)])
            k += UInt32(4)
        end
        @inbounds y[i] = (a + b) + (c + d)
    end
    return
end

function report(label, bytes, pass)
    pass()
    t = best(pass, 10)
    @printf("%-44s %7.2f ms  %6.1f GB/s\n", label, 1e3 * t, bytes / t / 1e9)
    return bytes / t
end

function probe(::Type{T}, rows, cols, count) where {T}
    host  = [rand(T, rows, cols) for _ in 1:count]
    mats  = [MtlArray(A) for A in host]
    tmats = [MtlArray(permutedims(A)) for A in host]
    x     = MtlArray(rand(T, cols))
    y     = Metal.zeros(T, rows)
    y32   = Metal.zeros(Float32, rows)
    bytes = count * rows * cols * sizeof(T)
    shape = "$T $(rows)x$(cols) x$count"
    rates = Dict{Symbol,Float64}()
    for alg in (:auto, :MPSGraph, :native)
        rates[alg] = try
            report("gemv $alg  $shape", bytes, function ()
                @with Metal.matmul_alg => alg begin
                    for A in mats
                        mul!(y, A, x)
                    end
                end
                Metal.synchronize()
            end)
        catch err
            println("gemv $alg  $shape: ", sprint(showerror, err)[1:min(end, 90)])
            0.0
        end
    end
    kernel = @metal launch = false dot_rows!(y32, tmats[1], x)
    rates[:julia] = report("gemv Julia kernel  $shape", bytes, function ()
        for A in tmats
            kernel(y32, A, x; threads = 256, groups = cld(rows, 256))
        end
        Metal.synchronize()
    end)
    ref = Float32.(host[1]) * Float32.(Array(x))
    err = maximum(abs, Array(y32) .- Float32.(host[end]) * Float32.(Array(x))) /
        maximum(abs, ref)
    @printf("    Julia kernel relative error: %.1e\n", err)
    return rates
end

println("== decode proxy ==")
r16 = probe(Float16, 16384, 4096, 8)
GC.gc()
r32 = probe(Float32, 16384, 4096, 4)
GC.gc()
probe(Float16, 4096, 4096, 16)
GC.gc()
println()

println("== launch overhead ==")
let v = Metal.rand(Float32, 4096), w = Metal.rand(Float32, 4096)
    chain = function (n)
        for _ in 1:n
            w .= v .* 1.0001f0 .+ w
        end
        Metal.synchronize()
    end
    chain(10)
    for n in (1, 1000)
        t = best(() -> chain(n), 10)
        @printf("%5d broadcasts: %8.3f ms  (%6.1f us each)\n", n, 1e3 * t, 1e6 * t / n)
    end
    A = Metal.rand(Float16, 1024, 1024)
    x = Metal.rand(Float16, 1024)
    y = Metal.zeros(Float16, 1024)
    small = function (n)
        for _ in 1:n
            mul!(y, A, x)
        end
        Metal.synchronize()
    end
    small(10)
    t = best(() -> small(500), 10)
    @printf("  500 small gemv (1024^2 F16): %8.3f ms  (%6.1f us each)\n", 1e3 * t, 1e6 * t / 500)
end
println()

println("== prefill proxy ==")
function gemm(::Type{T}, m, k, n) where {T}
    A = MtlArray(rand(T, m, k))
    B = MtlArray(rand(T, k, n))
    C = Metal.zeros(T, m, n)
    for alg in (:auto, :MPSGraph, :native)
        try
            f = () -> (@with Metal.matmul_alg => alg mul!(C, A, B); Metal.synchronize())
            f()
            t = best(f, 10)
            @printf(
                "gemm %-9s %-8s %5d x %5d x %4d  %7.2f ms  %7.1f GFLOP/s\n",
                alg, T, m, k, n, 1e3 * t, 2 * m * k * n / t / 1e9
            )
        catch err
            println("gemm $alg $T: ", sprint(showerror, err)[1:min(end, 90)])
        end
    end
    return nothing
end
gemm(Float16, 16384, 4096, 512)
gemm(Float32, 16384, 4096, 512)
println()

println("== decode roofline (weights read once per token) ==")
top16 = maximum(values(r16))
for (name, gb) in (
            ("0.6B f16", 1.2), ("4B f16", 8.0), ("8B f16", 16.0),
            ("4B 4-bit", 2.5), ("8B 4-bit", 4.7), ("14B 4-bit", 8.5),
            ("32B 4-bit", 19.0)
        )
    @printf("%-10s %5.1f GB  at the best F16 rate: %6.1f tok/s\n", name, gb, top16 / 1e9 / gb)
end
