# Milestone 0: can a memory-mapped weights file back an MtlArray without a
# copy, at what alignment, and what does it cost?
#
#     julia -t 10 --project=bench bench/probe_mmap.jl
#
# Writes a file of about 1 GB (Float16) under SCRATCH, maps it, wraps it with
# unsafe_wrap(MtlArray, ...) in several ways, and times a matrix-vector
# product on it. The memory comparison runs in child processes (one per
# case) so that each starts clean. The file is deleted at the end, also on
# error.
using Metal, Mmap, LinearAlgebra, Printf, Random

const MIN_METAL = v"1.13"
const SCRATCH   = "/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/" *
    "T/opencode/lllm-probes-scratch"
const FILE      = joinpath(SCRATCH, "weights-f16.bin")
const ROWS      = 16384                  # outputs
const COLS      = 4096                   # inputs
const MAT       = ROWS * COLS            # elements of one matrix: 128 MiB
const NMAT      = 8
const PAGE      = 16384
const HEAD      = 1010                   # a header that is not page aligned
const NBYTES    = PAGE + NMAT * MAT * 2 + PAGE

function check_environment()
    v = pkgversion(Metal)
    println("Metal.jl $v, device ", Metal.device().name,
        ", Threads.nthreads() = ", Threads.nthreads())
    if v < MIN_METAL
        error("Metal.jl $v is 5 to 11 times slower; need $MIN_METAL or later")
    end
    return nothing
end

best(f, n) = minimum(@elapsed(f()) for _ in 1:n)

function write_file()
    mkpath(SCRATCH)
    Random.seed!(2)
    open(FILE, "w") do io
        left = NBYTES ÷ 2
        while left > 0
            n = min(left, MAT)
            write(io, rand(Float16, n))
            left -= n
        end
    end
    return nothing
end

rss_mb() = parse(Int, strip(read(`ps -o rss= -p $(getpid())`, String))) / 1024
alloc_mb() = Metal.device().currentAllocatedSize / 2^20

function memory_line(label)
    @printf("  %-34s RSS %7.0f MB   Metal allocated %7.0f MB\n",
        label, rss_mb(), alloc_mb())
    return nothing
end

# the pointer of tensor i, as a safetensors file would place it
tensor_ptr(base::Ptr{UInt8}, byte) = Ptr{Float16}(base + byte)
aligned_byte(i)    = PAGE + i * MAT * 2          # page aligned
unaligned_byte(i)  = HEAD + i * MAT * 2          # 2 bytes past a 4-byte border

function product_pass(mats, x, y)
    return function ()
        for A in mats
            mul!(y, A, x)
        end
        Metal.synchronize()
    end
end

function try_case(f, label)
    try
        f()
    catch e
        println("  $label: FAILED: ", first(sprint(showerror, e), 300))
    end
    return nothing
end

# one case: wrap NMAT tensors with `wrap`, time wrap, first and later products
function case(label, wrap, ref_y, x)
    y = Metal.zeros(Float16, ROWS)
    local mats
    tw = @elapsed begin
        mats = [wrap(i) for i in 0:NMAT - 1]
        Metal.synchronize()
    end
    pass = product_pass(mats, x, y)
    t1   = @elapsed pass()
    err  = maximum(abs, Float32.(Array(y)) .- ref_y) / maximum(abs, ref_y)
    t    = best(pass, 10)
    @printf("  %-44s wrap %7.2f ms  first %7.2f ms  steady %6.2f ms  %6.1f GB/s  err %.1e\n",
        label, 1e3 * tw, 1e3 * t1, 1e3 * t, NMAT * MAT * 2 / t / 1e9, err)
    return t
end

function functional(x)
    println("== wrapping ==")
    # reference product of the last aligned and unaligned tensors on the CPU
    io = open(FILE, "r")
    m  = Mmap.mmap(io, Vector{UInt8}, NBYTES)
    base = pointer(m)
    println("  mapped $(NBYTES) bytes at ", repr(UInt(base)),
        " (mod page size: ", UInt(base) % PAGE, ")")

    xf    = Float32.(Array(x))
    cpu_y = function (byte_of)
        A = unsafe_wrap(Array, tensor_ptr(base, byte_of(NMAT - 1)), (ROWS, COLS))
        return Float32.(A) * xf
    end
    ref_a = cpu_y(aligned_byte)
    ref_u = cpu_y(unaligned_byte)

    # a: read-only map, one buffer per tensor, page aligned
    try_case("a") do
        case("read-only map, aligned tensors, 1 buffer each",
            i -> unsafe_wrap(MtlArray, tensor_ptr(base, aligned_byte(i)),
                (ROWS, COLS)), ref_a, x)
    end

    # b: same, tensors at byte 1010 + i * 2^28: not 4-byte aligned
    try_case("b") do
        case("read-only map, tensors at 2 mod 4 bytes",
            i -> unsafe_wrap(MtlArray, tensor_ptr(base, unaligned_byte(i)),
                (ROWS, COLS)), ref_u, x)
    end

    # c: one buffer over the whole file, tensors as views of it
    try_case("c") do
        local big
        tw = @elapsed begin
            big = unsafe_wrap(MtlArray, Ptr{Float16}(base), NBYTES ÷ 2)
            Metal.synchronize()
        end
        @printf("  one buffer over the whole file: wrap %.2f ms, %s\n",
            1e3 * tw, typeof(big))
        for (name, byte_of, ref) in (
                ("aligned", aligned_byte, ref_a),
                ("unaligned", unaligned_byte, ref_u)
            )
            case("one buffer, reshape(view) of it, $name",
                i -> begin
                    first = byte_of(i) ÷ 2 + 1
                    reshape(view(big, first:first + MAT - 1), ROWS, COLS)
                end, ref, x)
        end
    end

    # d: wrap a mapped Array (the Array method keeps the owner alive)
    try_case("d") do
        case("read-only map as Matrix, unsafe_wrap(MtlArray, A)",
            i -> begin
                A = unsafe_wrap(Array, tensor_ptr(base, aligned_byte(i)),
                    (ROWS, COLS))
                unsafe_wrap(MtlArray, A)
            end, ref_a, x)
    end

    # e: a tensor whose length is not a multiple of the page size
    try_case("e") do
        n = 1000
        v = unsafe_wrap(MtlArray, tensor_ptr(base, unaligned_byte(0)), (n,))
        ok = Array(v) == unsafe_wrap(Array, tensor_ptr(base, unaligned_byte(0)), (n,))
        println("  1000 elements at byte $(unaligned_byte(0)): contents equal = $ok")
    end

    # e2: an element type that needs 4-byte alignment at byte 1010
    try_case("e2") do
        v = unsafe_wrap(MtlArray, Ptr{Float32}(base + HEAD), (100,))
        println("  100 Float32 at byte $HEAD: wrapped, $(typeof(v))")
    end

    # f: writable map
    close(io)
    io2 = open(FILE, "r+")
    m2  = Mmap.mmap(io2, Vector{UInt8}, NBYTES)
    base2 = pointer(m2)
    try_case("f") do
        case("writable map, aligned tensors, 1 buffer each",
            i -> unsafe_wrap(MtlArray, tensor_ptr(base2, aligned_byte(i)),
                (ROWS, COLS)), ref_a, x)
    end
    # g: the GPU writes through to the mapped memory
    try_case("g") do
        v = unsafe_wrap(MtlArray, tensor_ptr(base2, aligned_byte(0)), (1024,))
        before = unsafe_wrap(Array, tensor_ptr(base2, aligned_byte(0)), (1024,))[1]
        v .= Float16(7)
        Metal.synchronize()
        after = unsafe_wrap(Array, tensor_ptr(base2, aligned_byte(0)), (1024,))[1]
        println("  GPU write into the writable map: $before -> $after")
    end

    # h: the same on a read-only map must not be done: report what the
    # kernel does without crashing the process
    println("  (a GPU write to a read-only map is not attempted: it would",
        " fault)")
    GC.@preserve m m2 nothing
    finalize(m2)
    close(io2)
    return nothing
end

# baseline: the same data copied into ordinary MtlArrays
function copied(x)
    println("== copied baseline ==")
    io = open(FILE, "r")
    m  = Mmap.mmap(io, Vector{UInt8}, NBYTES)
    base = pointer(m)
    xf   = Float32.(Array(x))
    A    = unsafe_wrap(Array, tensor_ptr(base, aligned_byte(NMAT - 1)), (ROWS, COLS))
    ref  = Float32.(A) * xf
    t = case("MtlArray(copy), aligned data",
        i -> MtlArray(unsafe_wrap(Array, tensor_ptr(base, aligned_byte(i)),
            (ROWS, COLS))), ref, x)
    GC.@preserve m nothing
    close(io)
    return t
end

function child(mode)
    check_environment()
    x = MtlArray(rand(Float16, COLS))
    y = Metal.zeros(Float16, ROWS)
    memory_line("start")
    io   = open(FILE, "r")
    m    = Mmap.mmap(io, Vector{UInt8}, NBYTES)
    base = pointer(m)
    if mode == "mapped"
        mats = [unsafe_wrap(MtlArray, tensor_ptr(base, aligned_byte(i)), (ROWS, COLS))
            for i in 0:NMAT - 1]
        memory_line("after wrap (nothing touched)")
    elseif mode == "copied"
        mats = [MtlArray(unsafe_wrap(Array, tensor_ptr(base, aligned_byte(i)), (ROWS, COLS)))
            for i in 0:NMAT - 1]
        memory_line("after copy to MtlArrays, map still open")
        finalize(m)
        m = nothing
        GC.gc()
        memory_line("after unmapping the file")
    end
    product_pass(mats, x, y)()
    memory_line("after first product")
    product_pass(mats, x, y)()
    memory_line("after second product")
    m === nothing || GC.@preserve m nothing
    println(read(ignorestatus(`footprint $(getpid())`), String) |>
        s -> join(filter(l -> occursin(r"Footprint|dirty|clean|Auth", l),
            split(s, '\n')), "\n"))
    return nothing
end

function main(args)
    if !isempty(args)
        return child(args[1])
    end
    check_environment()
    println("page size ", Metal.MTL.page_size(), " B; max buffer length ",
        Metal.MTL.max_buffer_length(Metal.device()) / 2^30, " GiB; unified ",
        Metal.device().hasUnifiedMemory)
    try
        write_file()
        println("wrote $(filesize(FILE)) bytes to $FILE")
        x = MtlArray(rand(Float16, COLS))
        functional(x)
        copied(x)
        GC.gc()
        println("\n== process memory, one child per case ==")
        for mode in ("mapped", "copied")
            println("case: ", mode)
            run(`$(Base.julia_cmd()) -t 2 --project=bench $(@__FILE__) $mode`)
        end
    finally
        rm(FILE; force = true)
        println("scratch file removed: ", !isfile(FILE))
    end
    return nothing
end

main(ARGS)
