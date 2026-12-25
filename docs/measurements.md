# lLLM.jl: milestone 0 measurements

Date: 25 December 2026. Branch `unit/probes`.

Machine: Apple M4 Max, 32 GPU cores, 36 GB, macOS 26.7.3, Julia 1.13.4,
Metal.jl 1.13.0 (`bench/Project.toml` unchanged), `julia -t 10`. Other agents
ran CPU-bound tests on the machine during the measurements, so numbers vary
by a few per cent from run to run (the Float16 library product measured
1.50e11 to 1.87e11 weights/s on different runs; the 1.50e11 run is the
first sweep below, taken while the machine was busy).

Everything is best of 10 after a warm-up, one `Metal.synchronize()` per
timing. "Weights/s" counts matrix elements; "tok/s (8B)" is weights/s divided
by 8.2e9, the number of weights a decode step of an 8B model reads.

Commands (from the repository root):

    julia --project=bench -e 'using Pkg; Pkg.instantiate()'
    julia -t 10 --project=bench bench/probe_q4.jl            # default
    julia -t 10 --project=bench bench/probe_q4.jl sweep      # all variants
    julia -t 10 --project=bench bench/probe_mmap.jl
    julia -t 10 --project=bench bench/probe_bf16.jl
    julia -t 10 --project=bench bench/feasibility_probe.jl   # earlier probe

## 1. The 4-bit matrix-vector product (the gate)

### Setup

A matrix of 4096 inputs and 16384 outputs, stored (in, out), random
`Float32` weights (normal, standard deviation 0.02), quantized per output
column in groups of g consecutive inputs with min/max (`scale = (max - min) /
15`, `offset = min`, both rounded to `Float16`, `w = scale * code + offset`).
32 copies of the packed matrix in separate GPU buffers (1.07 GB of codes,
1.3 GB with scales for g = 32, 1.2 GB for g = 64) are read per timing. The
copies hold the same values; the output is checked against the CPU product
of the dequantized matrix for the last copy (relative error is
`max|y - ref| / max|ref|`).

Layout, chosen for speed:

- Codes: eight to a `UInt32`, code k of a word in bits 4k..4k+3, the word
  for inputs 8w..8w+7 of output j at `P[w, j]`: the packed words of one
  output are contiguous, and one simdgroup (32 lanes) reads one output at a
  time. The same memory is read as `UInt8`, `UInt16` or `UInt64` words by
  re-viewing the array (little endian, so the same bit layout).
- Scale and offset of group k of output j: one `UInt32`, scale in the low and
  offset in the high 16 bits, `SO[k, j]`: one load fetches both.
- The offset term `offset * sum_i x_i` needs the group sums of x. A small
  kernel (`group_sums!`, one thread per group, 128 or 64 threads) computes
  them at the start of every timed pass, so the timing includes it. In a
  model the sums are shared by every matrix that multiplies the same x.
- Accumulation in `Float32`, x as `Float32`. The group sum is stored
  pre-divided by the number of words per group, because the kernel adds the
  offset term once per word (a first version added it once per word without
  the division and was wrong by a factor of 4 to 8; a CPU emulation of the
  layout found it. All numbers below are from the corrected kernel).

Kernel family (`q4_simd!`): one simdgroup computes C outputs; each lane reads
NW consecutive words per step; the lanes' partial sums are added with
`simd_shuffle_xor`; S simdgroups per threadgroup. Also `q4_thread!`: one
thread per output, with the outputs as the fast index of the arrays.

### Results

Rates of the three variants kept as the default (second run of the default
command; group size 32 and 64). `packed GB/s` counts codes plus scales and
offsets.

| Variant | g | ms per 32 matrices | packed GB/s | weights/s | tok/s (8B) | rel. error |
|---|---|---|---|---|---|---|
| `simd-u64-nw2-c1-s4` | 32 | 3.90 | 344 | 5.51e11 | 67 | 4.2e-7 |
| `simd-u32-nw2-c2-s4` | 32 | 3.92 | 343 | 5.49e11 | 67 | 4.7e-7 |
| `simd-u32-nw4-c1-s4` | 32 | 3.75 | 358 | 5.73e11 | 70 | 4.2e-7 |
| `simd-u64-nw2-c1-s4` | 64 | 3.61 | 334 | 5.95e11 | 73 | 4.9e-7 |
| `simd-u32-nw2-c2-s4` | 64 | 3.58 | 337 | 5.99e11 | 73 | 5.0e-7 |
| `simd-u32-nw4-c1-s4` | 64 | 3.68 | 328 | 5.83e11 | 71 | 4.5e-7 |

Baselines in the same runs (16384 x 4096 `Float16`, 8 matrices, 1 GB):

| Baseline | GB/s | weights/s | tok/s (8B) |
|---|---|---|---|
| library `mul!` `Float16` | 360 | 1.80e11 | 22 |
| plain Julia kernel `Float16` (`dot_rows!` of `feasibility_probe.jl`) | 291 | 1.45e11 | 18 |

Across five runs (three of the default command, two sweeps) the best 4-bit variant gave 5.9e11 to 6.3e11 weights/s
(72 to 77 tok/s equivalent), always at g = 64, and 5.5e11 to 5.8e11 at
g = 32. The 4-bit kernel therefore does 3.2 to 3.5 times the weights per
second of the library `Float16` product and 4.1 to 4.3 times those of the
plain `Float16` kernel.

### What was tried

Weights/s at g = 32 / g = 64, from the first sweep; `sweep` prints all of
it (about 50 variants per group size).

| Change | Result |
|---|---|
| One thread per output (`:thread`), `UInt32` words, outputs as the fast index | 3.1e11 / 3.2e11. Threads per group 32, 64, 128 or 256: no difference |
| Same with `Float16` accumulation and `Float16` x | 3.1e11 / 3.2e11, relative error 1.3e-3 / 1.5e-3: no faster and over the 1e-3 limit, so rejected |
| One simdgroup per output, 1 `UInt32` word per lane and step | 4.1e11 / 4.3e11 |
| Same, 2 words per lane | 5.4e11 / 5.4e11 |
| Same, 4 words per lane | 5.5e11 / 5.8e11 |
| 2 outputs per simdgroup, 2 words per lane | 5.6e11 / 5.9e11 (fastest `UInt32` form at g = 64) |
| 4 outputs per simdgroup | no better than 2; 5.3e11 / 5.9e11 with 2 words per lane |
| Reading `UInt8` (1 word, 1 output) | 1.7e11 / 1.7e11; with 4 bytes per lane and 4 outputs 4.4e11 / 4.8e11 |
| Reading `UInt16` | 2.7e11 at 1 word; best 4.9e11 (2 words, 4 outputs) |
| Reading `UInt64` words | 5.5e11 to 5.7e11 at g = 32 and 5.8e11 to 6.1e11 at g = 64, nearly independent of words per lane and outputs per simdgroup |
| Threadgroup size 32, 64, 128, 256, 512 threads (1, 2, 4, 8, 16 simdgroups) | within 4 per cent; 512 threads slightly slower |
| Group size 32 against 64 | 64 is 3 to 6 per cent faster: 4.5 against 5 bits per weight |
| Without `@inbounds` (scratch copy of the script, not kept) | 3.1e11 to 3.3e11 with the best variants: about half the speed. `@inbounds` is needed on every load |
| With `@fastmath` on the multiply-adds (scratch copy, not kept) | 5.7e11 to 6.3e11: within noise |
| Unrolling | not a separate setting: the loops over the code positions and over NW have constant trip counts and are unrolled by the compiler. The effect of unrolling shows in the NW rows: more words per step helps up to 2 to 4 |
| Where the group sums of x are computed | on the GPU in a first small kernel, in every timed pass; its cost is inside all numbers above. A CPU computation was not measured |

### What limits it (inferred, not measured separately)

The best variants read 330 to 360 GB/s of packed data. The library
`Float16` product reads 360 to 373 GB/s in the same runs, and 363 to 373
GB/s is the highest rate seen for any kernel in these probes. So the 4-bit
kernel is at about the memory rate of the machine, and the weights per
second are higher only because each weight is 4.5 to 5 bits instead of 16.
Variants that read narrower words or fewer bytes per instruction are slower
(`UInt8`: 1.7e11 to 4.8e11), which points at the number of load
instructions in flight as the limit for those and not at arithmetic. Nothing
here shows an arithmetic limit. This was not checked with a profiler.

### Verdict on the gate

The gate is met: 2.0e11 weights/s (25 tok/s equivalent for 8B) is exceeded
by 3 times, and 3.3e11 (40 tok/s, the milestone 4 target) by 1.8 times, for
the matrix-vector product alone. Several variants and both group sizes
pass. This is the product of one matrix of 4096 x 16384 repeated 32 times;
a whole decode step also has attention, normalisation, sampling, matrices of
other shapes (smaller ones will not reach the memory rate), and launch costs
(about 7 us each, `docs/plan.md`). The number says that the kernel is not
the obstacle; it does not predict the tokens per second of a model.

Not measured: matrices with fewer outputs or inputs (for example 1024 x 1024
or the 151,936-output vocabulary projection), a product with several
vectors (batch above 1), `Float16` x and output in the kernel interface as
the model will use it (x here is `Float32`, y `Float32`), cold caches
(matrices are read in a cycle over 1.3 GB, which I expect is larger than
the system cache of the chip, but I did not check).

## 2. Memory-mapped weights as `MtlArray` (`bench/probe_mmap.jl`)

A 1.07 GB file of random `Float16` values (page-aligned layout: eight
16384 x 4096 matrices of 128 MiB at byte offsets 16384 + i * 2^27; and
"misaligned": the same file read as matrices at 1010 + i * 2^27, 1010 mod 4
= 2, as a safetensors file with a 1002-byte header would place them).
Mapped with `Mmap.mmap` (`Vector{UInt8}`), tensors wrapped with
`unsafe_wrap(MtlArray, ptr, dims)`. Metal.jl 1.13 has this function: it
rounds the pointer down to a 16 kB page and the end up, makes a
`newBufferWithBytesNoCopy` buffer of shared storage over those pages, and
keeps the remainder as an offset into the buffer. Nothing in Metal.jl had to
be bypassed. The process was `julia -t 10`; the file was in the page cache
(it was written just before; reading from a cold disk was not measured, a
cold cache cannot be forced without root).

### Results

Eight tensors per row (1.07 GB), product `mul!(y, A, x)` with `A` 16384 x
4096 `Float16`. "Wrap" is the time to wrap eight tensors, "first" the first
pass over all eight, "steady" the best of 10 later ones. Numbers from the
last of four runs; wrap times differ by 10 to 30 per cent between runs.

| Case | wrap | first pass | steady | GB/s | rel. error vs CPU |
|---|---|---|---|---|---|
| read-only map, page-aligned tensors, one buffer each | 38 ms | 211 ms | 2.98 ms | 361 | 4.7e-4 |
| read-only map, tensors at byte 2 mod 4, one buffer each | 7.6 ms | 13.6 ms | 2.95 ms | 364 | 4.7e-4 |
| one buffer over the whole file, tensors as `reshape(view(...))`, aligned | 0.63 ms | 12.2 ms | 2.92 ms | 368 | 4.7e-4 |
| same, tensors at byte 2 mod 4 | 0.71 ms | 3.4 ms | 2.94 ms | 365 | 4.7e-4 |
| read-only map as `Matrix`, `unsafe_wrap(MtlArray, A)` (keeps the map alive) | 18 ms | 17 ms | 3.03 ms | 355 | 4.7e-4 |
| writable map (`r+`), one buffer each | 8 to 11 ms | 15 to 18 ms | 2.98 to 3.04 ms | 354 to 360 | 4.7e-4 |
| ordinary `MtlArray` copied from the map | 201 to 236 ms | 22 to 26 ms | 3.0 to 3.3 ms | 322 to 357 | 4.7e-4 |

The error is that of the library `Float16` product against a `Float32` CPU
product; it is equal for all rows. The "first pass" of the first row is
long (211 to 284 ms over runs) because those are the first pages the GPU
touches in the process (the cases run in the order of the table); later
cases find them already known to the process. So the cost of mapping 1 GB
the first time is about 0.2 to 0.3 s with the file in the page cache, once.

Other results:

- Read-only mapping works: `Mmap.mmap` of a file opened `"r"` is `PROT_READ`,
  and Metal accepted it and the GPU read it. A GPU write to such memory was
  not attempted (it would fault).
- A writable mapping also works, and a GPU write reaches the mapped memory
  (`v .= 7` on a wrapped array of the mapping changed the first element seen
  through the CPU `Array` from 0.3208 to 7.0). Not checked: that the change
  reaches the file on disk.
- Pointer alignment: 16 kB is not required of the tensor. Metal.jl wraps the
  enclosing pages and sets an offset. What is required is that the pointer is
  aligned for the element type (Julia's check in `unsafe_wrap`): a `Float16`
  tensor at byte 2 mod 4 is accepted and gives correct products; 100
  `Float32` at byte 1010 raise `ArgumentError: Pointer ... is not
  sufficiently aligned for elements of type Float32`. A `UInt16` (bfloat16)
  tensor, which is also 2-byte aligned, is therefore fine. Whether the
  product kernels run at full rate on any offset was measured only for the
  library `Float16` product at 2 mod 4 and at page alignment (equal rates).
- Length: a multiple of the page size is not required (1000 `Float16`
  elements at byte 1010 wrapped, contents equal). The mapping itself covers
  whole pages.
- One buffer over the whole file (1.07 GB; the device limit is 21 GiB) with
  tensors as `reshape(view(big, a:b), rows, cols)` works at arbitrary
  element offsets, and is the cheapest way (wrapping 0.1 to 0.6 ms). `Metal.jl`
  also keeps the array an `MtlArray` after `view` and `reshape`.
- Process memory (separate processes, `julia -t 2`, 8 tensors, 1.07 GB;
  start-up level 701 MB RSS, 1 MB Metal allocated):

| Case | RSS after products | `footprint` | `device.currentAllocatedSize` |
|---|---|---|---|
| mapped and wrapped | 724 MB | 746 MB | 1025 MB |
| copied into `MtlArray`s, map still open | 2750 MB | not taken | 1025 MB |
| copied, then the map released (`finalize`, `GC.gc`) | 1728 MB | 1751 MB | 1025 MB |

  In the mapped case the process holds about 22 MB more than at start-up:
  the weights are not counted in its resident or its own footprint; the
  pages belong to the file cache. In the copied case the process holds 1.0
  GB more (the copy); while the map is open as well, both count in the
  resident size. "Metal allocated" counts the wrapped buffer in the mapped
  case (1025 MB) as well as the copy in the other, so that number does not
  tell them apart. That the data exists once is inferred from RSS and
  `footprint`, not from a direct view of the page cache.

### Verdict

A memory-mapped weights file can back `MtlArray`s without a copy, today, in
Metal.jl 1.13: `unsafe_wrap(MtlArray, Ptr{T}(base + byte_offset), dims)`
over an `Mmap` of the file, read-only is enough. The rate of a product on
such memory is the same as on a copy (343 to 368 against 322 to 357 GB/s,
within noise). Loading becomes a map and a wrap (under 50 ms for 1 GB, plus
about 0.2 to 0.3 s once for the first touch of pages in the file cache), not
1 GB of copying (0.2 s) and not 1 GB of extra private memory.

What the on-disk layout needs: no padding between tensors. A tensor must
start at a multiple of its element size (a safetensors header whose length
is a multiple of 8 gives that for all element types, inferred from the
alignment rule above and not tested on a real file; for `Float16`, bfloat16
and bytes any even offset works, which was tested). Page
alignment, and padding to it, are not needed. For quantized weights read
as `UInt32` or `UInt64` words by a kernel, the codes of a tensor must start
at a multiple of 4 or 8 bytes in the file (or the kernel must read bytes,
which was 1.7e11 to 4.8e11 weights/s against 5.5e11 to 6.2e11 for wider
words). That is a condition on lLLM's own quantized format (milestone 4):
align each tensor to 16 bytes, and nothing else changes. The cost of using
the mapped file as it is: the first use of each page reads the file, so a
cold start with the file not in memory takes the disk's read time for the
whole file (not measured); the memory counts against the file cache, which
the system may drop and re-read under pressure (not measured). Not tested:
a file on an external or network disk, more than one file mapped at a time,
and a bfloat16 file.

## 3. bfloat16 weights (`bench/probe_bf16.jl`)

16384 outputs, 4096 inputs, 8 matrices (1 GB), `x` `Float32` (`Float16` for
the library call). bfloat16 weights are the upper 16 bits of random `Float32`
values; the kernel reads two weights in a `UInt32` word, `reinterpret(Float32,
word << 16)` for the first and `reinterpret(Float32, word & 0xffff0000)` for
the second. One simdgroup per output, each lane NW consecutive words per
step. Relative errors against a CPU `Float32` product: 2e-6.

| Kernel | GB/s | weights/s | tok/s (8B, 16-bit) |
|---|---|---|---|
| library `mul!` `Float16` | 368 | 1.84e11 | 22 |
| plain kernel, one thread per output, bfloat16 | 286 | 1.43e11 | 17 |
| simdgroup per output, `Float16` weights, 2 words per lane | 354 | 1.77e11 | 22 |
| simdgroup per output, `Float16` weights, 4 words per lane | 366 | 1.83e11 | 22 |
| simdgroup per output, bfloat16, 2 words per lane | 367 | 1.84e11 | 22 |
| simdgroup per output, bfloat16, 4 words per lane | 371 | 1.85e11 | 23 |

Numbers from a second run; the first run gave the same ranking (library 1.79e11,
bfloat16 4 words 1.83e11, `Float16` same kernel 1.82e11; the 2-word `Float16`
case varied most, 1.43e11 to 1.77e11).

Verdict: a Julia kernel that converts bfloat16 in the kernel runs at the
rate of the library `Float16` product, 1.85e11 weights/s, within noise.
bfloat16 files such as Qwen3's can be used as they are, with no conversion
pass, when the weights are laid out as one (in, out) matrix; no problem with
the conversion cost is visible (it is the same kernel structure as for
`Float16`). Not measured: a real bfloat16 file. The kernel reads an (in, out)
column-major array, which is how a row-major (out, in) PyTorch weight appears
in Julia (inferred from the safetensors format, not tested).

## Summary

| Task | Result | Gate or comparison |
|---|---|---|
| 4-bit product | 5.9e11 to 6.3e11 weights/s (g = 64), 5.5e11 to 5.8e11 (g = 32), 330 to 360 GB/s | gate 2.0e11 met (3x); 3.3e11 met (1.8x); library `Float16` 1.8e11 |
| mapped file as `MtlArray` | works without a copy, read-only included, any offset aligned to the element type | steady rate equal to a copy; 1 GB less private memory |
| bfloat16 product | 1.85e11 weights/s, equal to the `Float16` library product | uses the file as it is |

## 4. Metal.jl in a compiled application (`bench/app_probe/`)

Date: 25 December 2026. Branch `unit/appprobe`. Apple M4 Max, macOS 26,
Julia 1.13.4, Metal.jl 1.13.0, PackageCompiler 2.4.5 (resolved from the
`build/` environment). The probe is a package `MetalAppProbe` (dependencies:
Metal, `LinearAlgebra`, `Printf`) with `julia_main()::Cint`. It prints the
Metal.jl version, `Metal.functional()` and the device; multiplies a `Float16`
`MtlArray` matrix with a vector by the library `mul!` and checks the result
against a CPU product; compiles and runs a hand-written `@metal` kernel (one
thread per output, the plain kernel of `bench/feasibility_probe.jl` without
unrolling) and checks it; runs a second kernel (`saxpy!`, `Int32`) that the
precompile run never executes, with a constant `k` that can be changed on
the command line (`--novel=<k>`) so that its GPU code is new to each process;
times a 1 GB `Float16` product (8 matrices of 16384 by 4096). It returns 0
only if all checks pass. Mirrored from `sllm`: `incremental = false`,
`filter_stdlibs = true`, a precompile execution file that calls the same code
(on small sizes, `--small`). Not mirrored: Comonicon (the app is built with
`PackageCompiler.create_app` directly), so Comonicon's own code and the
`[sources]` entry for the package are not part of the test.

Commands (repository root; the output directory is outside the repository):

    julia --project=bench/app_probe -e 'using Pkg; Pkg.instantiate()'
    julia --project=bench/app_probe/build -e 'using Pkg; Pkg.instantiate()'
    OUT=/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/T/opencode/lllm-appprobe-build
    /usr/bin/time -l julia --project=bench/app_probe/build \
        bench/app_probe/build.jl $OUT
    $OUT/MetalAppProbe/bin/MetalAppProbe                  # all checks
    $OUT/MetalAppProbe/bin/MetalAppProbe --novel=11       # new GPU code
    $OUT/MetalAppProbe/bin/MetalAppProbe --functional     # start-up only
    julia --project=bench/app_probe -e 'using MetalAppProbe; MetalAppProbe.main()'

The other agent's CPU tests ran on the machine throughout. The first runs
were on a quiet machine; later ones, at a load average of 28, are marked
"busy". Compare only numbers of the same kind.

### Build (measured)

| | Build 1 | Build 2 | Build 3 (final probe) |
|---|---|---|---|
| result | success | success | success |
| wall time | 260 s | 150 s | 161 s |
| peak resident memory (`time -l`) | 8.8 GB | 9.9 GB | 8.7 GB |
| app directory | 961 MB | 962 MB | 975 MB |
| note | packages not yet precompiled for this environment (105 s of the 260 s) | probe with `saxpy!` | probe with `--novel` |

`incremental = false, filter_stdlibs = true` built at the first attempt; the
variants `filter_stdlibs = false` and `incremental = true` were not needed and
not tried (the script accepts `nofilter` and `incremental`). The 13 GB that
the sllm README gives for its image is more than this probe needed (8.7 to
9.9 GB); the probe is a much smaller program. The app directory holds
`lib/julia/sys.dylib` (575 MB), the bundled artifacts (282 MB; 266 MiB listed
by PackageCompiler: `LLVMGPU_jll`, `pocl_standalone_jll`,
`SPIRV_LLVM_Backend_jll`, `LLVMDowngrader_jll`, `SLEEF_jll` and others, mostly
for the other GPU back ends of Metal's dependencies) and the Julia libraries.
`sllm` is 439 MB without Metal.jl, so Metal.jl adds about 0.5 GB (inferred
from the two sizes, not from a build of `sllm` with Metal).

### Run (measured)

All runs `PASS`, exit status 0. Matrix sizes: 1024 by 512 for the first
three rows; errors against the CPU, relative: library 2e-4 to 4e-4
(`Float16` output), kernel 0 (`Float32`).

| Quantity | Compiled app | `julia --project=bench/app_probe` |
|---|---|---|
| Metal.jl, device | 1.13.0, M4 Max, `functional` true | same |
| first library `mul!` (includes loading) | 0.075 to 0.10 s (quiet) | 0.23 to 0.35 s |
| later library `mul!`, 1024 by 512 | 0.00016 s | 0.00016 s |
| first call of the hand-written kernel (compiled in the image) | 0.010 to 0.015 s | 0.011 to 0.026 s |
| later call of it | 0.0003 to 0.0006 s | 0.0006 s |
| first call of the kernel not in the precompile run | 0.08 to 0.16 s | 0.07 to 0.19 s |
| the same kernel in a second process | 0.0105 s (once) to 0.06 s (busy) | 0.027 s |
| 1 GB `Float16` product, quiet | 331 to 373 GB/s (7 runs) | 357, 369 GB/s |
| 1 GB `Float16` product, busy | 225 to 245 GB/s | 97 to 244 GB/s |
| `--functional` only, quiet | 0.34 to 0.36 s | not measured quiet |
| `--functional` only, busy | 0.66 to 0.87 s | 2.4 to 3.3 s (`using Metal; Metal.functional()`) |
| whole run, quiet | 3.0 s | 6 s (first, with compile) |
| first start of a fresh build | 8 to 23 s | |

The plain `julia` reference for the product on a quiet machine is about
370 GB/s (section 3); the compiled app reaches the same, 331 to 373 GB/s. The
compiled app runs with one thread by default; `JULIA_NUM_THREADS=10` made no
difference to the rate.

### Relocation and depot (measured)

| Test | Result |
|---|---|
| run from `/` and from `/usr` | PASS |
| directory moved to another path (`mv`), run from `/usr` | PASS, all numbers as before |
| `JULIA_DEPOT_PATH` and `HOME` both pointing to empty directories | PASS, 320 GB/s on that run (236 busy); both directories were still empty afterwards |
| `env -i` (no environment at all) | PASS |
| `otool -L` of the executable | `@rpath/libjulia*.dylib` and `libSystem`, nothing outside the bundle |

So the artifacts that Metal.jl needs at run time (`LLVMDowngrader_jll`,
`LLVMGPU_jll` and the others) are taken from `share/julia/artifacts` inside
the app, not from `~/.julia`. `sys.dylib` still contains about 7600 strings
with `/Users/johannes.blaschke/.julia` (source paths in the image: inferred
to be debug and method location data, since the empty-depot run worked).
Metal.jl needs no external Metal toolchain: it writes AIR itself and the
operating system links it into a pipeline (read from the Metal.jl source, not
tested separately); the probe ran on a machine with Xcode tools, and a machine
without them was not tried.

### GPU code in the image (measured, interpreted)

A kernel run during the precompile execution costs 0.010 s at its first call
in every new process, equal across five runs and across the two executables,
so it is stored in the system image and not compiled again. A kernel that the
precompile run did not execute (`saxpy!`) needs 0.06 to 0.19 s at its first
call in a new process. Metal.jl 1.13 has no on-disk kernel cache of its own
that was found (grep of the Metal.jl source for a disk cache; runs with an
empty depot behaved the same); it keeps compiled kernels in package and system images. When the same
new kernel was run a second time in a new process, the first call took 0.027 s
(plain `julia`) or 0.06 to 0.085 s (app, busy), against 0.10 to 0.19 s the
first time; the likely cause is a cache of the operating system's shader
compiler (Metal.jl's source says the system's shader cache is keyed on the
library contents), not verified. Consequence for lLLM: compile the decode and
prefill kernels for the real model types during the precompile run, and keep
the kernel set free of data-dependent type parameters; a missed kernel costs
about 0.1 s once per process, not a failure.

### Warnings (measured)

- `jlopt: WARNING: failed to create target machine for 'x86_64-unknown-linux-gnu'`
  8 times while Julia precompiled `JuliaIR` (a dependency of Metal.jl), in
  every build; harmless, not from the application.
- The linker prints `ld: warning: reexported library with install name
  '@rpath/libunwind.1.dylib' ... couldn't be matched`; the app runs. (The
  sllm build is likely to print the same; not checked.)
- No `--trim` was used and none was tried. No warning about missing
  artifacts, no Gatekeeper or signature dialog (the signature of the
  executable was not examined).
- The first start of a newly built app took 8 to 23 s against 3 s for later
  starts (the sllm README reports 9 s too); cause not investigated, probably
  the first-load checks of the operating system.

### Verdict

Measured: Metal.jl 1.13 works inside an executable built by
`PackageCompiler.create_app` with `incremental = false` and
`filter_stdlibs = true`. The library `Float16` product and a hand-written
`@metal` kernel are correct, the 1 GB product runs at the plain `julia` rate
(about 370 GB/s on a quiet machine), the app starts in about 0.35 s, and it
runs after being moved and with empty `JULIA_DEPOT_PATH` and `HOME`.
Kernels compiled during the precompile run are kept in the image.

So lLLM's GPU backend can be shipped inside the compiled `sllm` as far as
this probe shows. Caveats: the app grows by about 0.5 GB; the build needs
about 9 to 10 GB of memory for this small app (`sllm` itself needs more: the
README says 13 GB); kernels not exercised by the precompile run compile at
run time (0.1 s each, once per process); a user needs a Mac with Apple
silicon (the build must be made on one, since the precompile run uses the
GPU: it did here). Not tested, so not claimed: the Comonicon build route and
`sllm`'s own `[sources]` layout, a machine without Xcode, an app on another
Mac than the build machine, `incremental = true`, `filter_stdlibs = false`,
a GitHub runner build (macOS runners have no GPU access that was checked),
and a code-signed or notarised release.
