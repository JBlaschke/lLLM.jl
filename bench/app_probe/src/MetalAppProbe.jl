# A stand-in for the GPU part of a compiled application: see
# bench/app_probe/build.jl and docs/measurements.md, section 4.
module MetalAppProbe

using LinearAlgebra
using Metal
using Printf

export julia_main

const MIN_METAL = v"1.13"

best(f, n) = minimum(@elapsed(f()) for _ in 1:n)

# y[i] = dot(Wt[:, i], x): the weights of one output are contiguous.
function dot_rows!(y, Wt, x)
    i = thread_position_in_grid().x
    n = size(Wt, 1) % UInt32
    if i <= length(y)
        a = 0f0
        k = UInt32(1)
        @inbounds while k <= n
            a += Float32(Wt[k, i]) * Float32(x[k])
            k += UInt32(1)
        end
        @inbounds y[i] = a
    end
    return
end

function launch_dot_rows!(y, Wt, x)
    n       = length(y)
    kernel  = @metal launch = false dot_rows!(y, Wt, x)
    threads = min(n, Int(kernel.pipeline.maxTotalThreadsPerThreadgroup))
    groups  = cld(n, threads)
    kernel(y, Wt, x; threads, groups)
    return nothing
end

# Run only outside the precompile workload, so that its GPU code is
# compiled in the running process.
function saxpy!(y, x, ::Val{K}) where {K}
    i = thread_position_in_grid().x
    if i <= length(y)
        @inbounds y[i] += Int32(K) * x[i]
    end
    return
end

function run_novel(n, k)
    x  = MtlArray(Int32.(1:n))
    y  = MtlArray(fill(Int32(2), n))
    go = function ()
        @metal threads = 256 groups = cld(n, 256) saxpy!(y, x, Val(k))
        Metal.synchronize()
    end
    t1 = timed(go)
    t2 = best(go, 3)
    ok = Array(y) == Int32.(2 .+ 4k .* (1:n))
    @printf("novel saxpy k=%d first %.4f s  later %.6f s\n", k, t1, t2)
    return ok
end

function relerr(a, b)
    a = Float64.(Array(a))
    b = Float64.(Array(b))
    return maximum(abs.(a .- b)) / maximum(abs.(b))
end

timed(f) = (t = time_ns(); f(); (time_ns() - t) / 1e9)

function run_checks(rows, cols; verbose = true)
    ok     = true
    W      = Float16.(randn(Float32, cols, rows) ./ 8)
    x      = Float16.(randn(Float32, cols))
    Wg     = MtlArray(W)
    xg     = MtlArray(x)
    yref   = Float32.(W') * Float32.(x)

    # library product: y = W' x
    yg     = Metal.zeros(Float16, rows)
    lib    = () -> (mul!(yg, Wg', xg); Metal.synchronize())
    t1     = timed(lib)
    t2     = best(lib, 3)
    e_lib  = relerr(yg, yref)
    ok    &= e_lib < 1e-2
    verbose && @printf("library mul!  first %.4f s  later %.6f s  err %.1e\n",
        t1, t2, e_lib)

    # hand-written kernel
    yk     = Metal.zeros(Float32, rows)
    ker    = () -> (launch_dot_rows!(yk, Wg, xg); Metal.synchronize())
    t1     = timed(ker)
    t2     = best(ker, 3)
    e_ker  = relerr(yk, yref)
    ok    &= e_ker < 1e-2
    verbose && @printf("@metal kernel first %.4f s  later %.6f s  err %.1e\n",
        t1, t2, e_ker)
    return ok
end

function throughput(rows, cols, count)
    mats = [MtlArray(Float16.(randn(Float32, cols, rows) ./ 8))
            for _ in 1:count]
    x    = MtlArray(Float16.(randn(Float32, cols)))
    y    = Metal.zeros(Float16, rows)
    run  = function ()
        for W in mats
            mul!(y, W', x)
        end
        Metal.synchronize()
    end
    run()
    t     = best(run, 5)
    bytes = 2.0 * rows * cols * count
    finalize.(mats)
    return bytes / t / 1e9, bytes
end

# --novel=<k> changes a constant in the kernel, hence its GPU code.
function novel_k(args)
    for a in args
        startswith(a, "--novel=") && return parse(Int, a[9:end])
    end
    return 3
end

function main(args = String[])
    t0 = time_ns()
    if "--functional" in args
        println(Metal.functional())
        return 0
    end
    v = pkgversion(Metal)
    @printf("Metal.jl %s, functional %s, device %s\n",
        v, Metal.functional(), Metal.device().name)
    @printf("Threads.nthreads() = %d, Julia %s\n", Threads.nthreads(), VERSION)
    ok = v >= MIN_METAL && Metal.functional()
    if "--small" in args
        ok &= run_checks(256, 512)
    else
        ok &= run_checks(1024, 512)
        ok &= run_checks(16384, 4096; verbose = false)
        ok &= run_novel(1 << 20, novel_k(args))
        # 16384 x 4096 Float16 = 128 MiB per matrix, 8 matrices = 1 GiB
        rate, bytes = throughput(16384, 4096, 8)
        @printf("1 GB Float16 product: %.0f GB/s (%.2f GB)\n", rate / 1,
            bytes / 1e9)
    end
    @printf("total in julia_main: %.2f s\n", (time_ns() - t0) / 1e9)
    println(ok ? "PASS" : "FAIL")
    return ok ? 0 : 1
end

function julia_main()::Cint
    try
        return Cint(main(ARGS))
    catch err
        Base.display_error(stderr, err, catch_backtrace())
        return Cint(2)
    end
end

end
