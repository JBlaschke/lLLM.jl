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
with the builder's `~/.julia` as an absolute path (source paths in the
image: inferred to be debug and method location data, since the
empty-depot run worked).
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

## 5. The Metal backend (`ext/lLLMMetalExt/`, `bench/decode.jl`)

Date: 25 December 2026. Branch `unit/metal`. Same machine as above (M4 Max,
Julia 1.13.4, Metal.jl 1.13.0, `julia -t 10`). Other agents were using the
machine: `uptime` shows load averages of 4.5 to 7 at every measurement, and
the numbers moved by about 5 per cent from run to run. The weights are the
bfloat16 files of Qwen3-0.6B and Qwen3-4B, read as they are (no copy);
everything computed is `Float32`.

Commands:

    julia -t 10 --project=bench bench/decode.jl [--model NAME] [--runs N]
    julia -t 10 --project=bench bench/chat.jl --device metal --model Qwen/Qwen3-4B "..."
    LLLM_METAL=1 julia --project=bench test/runtests.jl metal
    LLLM_METAL=1 LLLM_LIVE=1 julia -t 10 --project=bench test/runtests.jl live_metal

### Speed through `generate`

`bench/decode.jl`: greedy, 256 tokens after a prompt of 180 tokens (the best
of 8 runs), the 2000-token prefill through `prefill!` (best of 8), the load
(`load_model` and the tokenizer), `Sys.maxrss()` at the end, `uptime`.

| model | decode | prefill (2000) | load | maxrss |
|---|---|---|---|---|
| Qwen3-0.6B | 136.2 tok/s (target 100) | 1823 tok/s | 0.7 s | 1.0 GiB |
| Qwen3-4B | 34.5 tok/s (target 23) | 408 tok/s | 0.7 s | 1.0 GiB |

Lines as printed (the prefill rate of the 0.6B line is from the later run,
after the prefill kernel, 15:21; the others at 15:17 and 15:19):

    Qwen/Qwen3-0.6B: decode 136.2 tok/s (256 tokens after 180), prefill 1269.0 tok/s (2000), load 0.7 s, memory 1.01 GiB; 15:17  up 15 days, 14:09, 71 users, load averages: 6.57 5.77 7.43
    Qwen/Qwen3-4B: decode 34.5 tok/s (256 tokens after 180), prefill 408.0 tok/s (2000), load 0.7 s, memory 1.0 GiB; 15:19  up 15 days, 14:11, 71 users, load averages: 6.51 5.82 7.21
    Qwen/Qwen3-0.6B: decode 135.7 tok/s (256 tokens after 180), prefill 1823.0 tok/s (2000), load 0.7 s, memory 1.01 GiB; 15:21  up 15 days, 14:14, 71 users, load averages: 5.54 5.79 7.02

Run again after the merge into `main`, by the reviewer (default 5 runs):

    Qwen/Qwen3-0.6B: decode 135.1 tok/s (256 tokens after 180), prefill 1846.0 tok/s (2000), load 0.7 s, memory 1.01 GiB; 15:26  up 15 days, 14:18, 71 users, load averages: 4.57 5.12 6.37
    Qwen/Qwen3-4B: decode 34.0 tok/s (256 tokens after 180), prefill 513.0 tok/s (2000), load 0.7 s, memory 0.98 GiB; 15:27  up 15 days, 14:19, 71 users, load averages: 6.28 5.54 6.42

The 4B prefill differs between the two runs (408 and 513 tok/s) and
nobody has looked at why.

Memory: the maxrss is small because the weights are the mapped file, which
the process does not count (they sit in the file cache, 1.2 GB and 8 GB).
`footprint` of the process after a short 4B run showed 2.4 GB (the
`Context` has a 4096-position cache of `Float32`: 4.8 GB for the 4B, in
private GPU memory, which is not in that number either). Neither is the
memory the model needs; that is about the file size plus the cache.
The load time is the opening and wrapping of the file: nothing is read until
the first step touches the weights (the first token after a load is slow).

The 4B run through `bench/chat.jl --device metal --model Qwen/Qwen3-4B
--no-think "What is the capital of France? Answer in one sentence."`
answered "The capital of France is Paris." (24 tokens prompt, first call
5.4 s because the kernels compile and the file is read).

### Where a decode step goes

Isolated time of each operation (a loop of 300 launches of the same one,
one synchronisation at the end; so launch cost included), the count per
step, and the product. n = 300 positions in the cache. The parts add up to
more than the step because in a real step the GPU runs while the CPU
issues the next launches.

| Qwen3-0.6B | per step | each | total |
|---|---|---|---|
| products q, k, v, o, gate, up, down | 196 | 14.4 µs | 2.82 ms |
| rmsnorm (hidden, q heads, k heads) | 113 | 13.9 µs | 1.57 ms |
| rope | 56 | 12.9 µs | 0.72 ms |
| cache store | 56 | 7.1 µs | 0.40 ms |
| attention (n = 300) | 28 | 62.9 µs | 1.76 ms |
| swiglu, 2 sums | 84 | 5.2 µs | 0.43 ms |
| embed | 1 | 9.5 µs | 0.01 ms |
| vocab product (151936 x 1024) | 1 | 850 µs | 0.85 ms |
| sum of the parts | | | 8.57 ms |
| `forward!`, one token, no copy | | | 6.25 ms |
| `forward!` + copy of the logits (synchronised) | | | 7.39 ms |
| copy of finished logits (600 kB) | | | 0.29 ms |
| `sample`, greedy, on the CPU | | | 0.16 ms |

| Qwen3-4B | per step | each | total |
|---|---|---|---|
| products | 252 | 78.7 µs | 19.82 ms |
| rmsnorm | 145 | 9.2 µs | 1.34 ms |
| rope | 72 | 3.2 µs | 0.23 ms |
| cache store | 72 | 2.3 µs | 0.16 ms |
| attention (n = 300) | 36 | 34.8 µs | 1.25 ms |
| swiglu, 2 sums | 108 | 6.1 µs | 0.66 ms |
| vocab product (151936 x 2560) | 1 | 2167 µs | 2.17 ms |
| sum of the parts | | | 25.65 ms |
| `forward!`, one token, no copy | | | 27.61 ms |
| `forward!` + copy of the logits (synchronised) | | | 31.33 ms |
| copy of finished logits | | | 0.24 ms |
| `sample`, greedy | | | 0.16 ms |

The 0.6B step is launch-bound: about 560 launches at 6 to 7 µs each
(Metal.jl's own cost of encoding a dispatch, measured above as 7 µs for a
kernel that does nothing) is 4 ms of the 6.25 ms, and the weights (1.2 GB
at 370 GB/s) are 3.3 ms of GPU time. The 4B step is bandwidth-bound: 8 GB in
27.6 ms is 290 GB/s, with the products taking 19.8 of the 25.6 ms. The copy
of the logits and `sample` are 0.45 ms of a 7.3 ms step (0.6B), 0.4 ms of
32 ms (4B); the logits are copied after the step has finished, so most of
the difference between "no copy" and "+ copy" is waiting for the GPU, which
a step has to do anyway before it can sample. No GPU argmax was added.

Prefill, Qwen3-0.6B: 512 tokens in 145.6 ms (3516 tok/s) from an empty
cache. For one chunk of 512 queries at n = 2000, `attention` takes 13.4 ms
a layer (2.2 ms at n = 512), a product of 1024 x 3072 with 512 columns
0.46 ms, `rmsnorm` of 1024 x 512 0.13 ms.

### What was tried

Steps of the 0.6B decode, each measured through `bench/decode.jl`:

| change | decode |
|---|---|
| first version: `@metal` on every call, `x + y` broadcast, `copyto!` of views into the cache | 31.7 tok/s (28 ms a step, CPU-bound) |
| compiled kernel objects kept (`@metal launch = false`, a dictionary), own kernels for the sum and the cache write (the broadcast took 190 to 270 µs, the view copy 145 µs, the `@metal` lookup about 40 µs more than a held call), own `swiglu` | 100.5 tok/s |
| attention with 16 simdgroups per query instead of 4 (the keys are walked serially, and the first version left the GPU idle: 89 to 33 µs at n = 440, 198 to 65 µs at n = 1000) | 136.9 tok/s |

The decode rate falls with the length of the context (125 tok/s at 48
generated tokens, 100 at 256 before the third change), so a measurement
with 16 tokens says nothing.

Prefill, 2000 tokens, 0.6B: 1107 to 1270 tok/s (two sessions) with the
first attention kernel (a simdgroup per key), 1823 with
`attention_block_kernel!` (32 keys at a time).

Not tried: fusing the norms with the products or with `rope!`, one kernel
for the `q`, `k`, `v` products, a GPU argmax, a tiled attention that shares
the keys between queries (the `simdgroup_matrix` operations), a library
product for the single column. The first was not needed to reach the target
and each needs a change of `forward!` or a bigger kernel; the launch count
(560 a step) is what limits the 0.6B now.

Library products for `T > 1`: `mul!(y, Wt', x)` with `Wt` a `BFloat16`
matrix and `x` `Float32` works and is exact to 1.5e-6 relative in the
probe, at 4.8 TFLOP/s (`matmul_alg` `:auto`; 5.8 for `:tensor`, 2.7 for
`:native`) for 1024 x 3072 with 512 columns. It needs macOS 26 for the
bfloat16 tensor operations.

### Accuracy

- Tiny model, GPU against the CPU with the same Float16-rounded weights:
  largest difference 2.7e-5 for all positions (40 tokens), 7.6e-6 for the
  last (a smoke test; the tests use 1e-3).
- Qwen3-0.6B against the logits `transformers` recorded in float32
  (`test/live_metal_model.jl`, tolerance 2e-2): largest difference at the
  recorded indices 6.1e-5 (p0), 1.8e-4 (p1), 2.3e-4 (p2), worst 2.3e-4
  (1.9e-4 before the prefill attention kernel was replaced).
  Where the top five of a position differ from the recorded order, the
  values are within the tolerance (the test checks it). Greedy 48 tokens equal for both
  prompts (`test/live_metal_generate.jl`), also with `chunk = 7`.


## 6. Through sLLM, long prompts, and GPU memory

Date: 25 December 2026, `main` after the merge of `unit/backend`, sLLM
from the branch `lllm-local-backend`. Same machine and versions as
section 5. Load averages were 2 to 4 for the sLLM runs; the long-prompt
table was taken 12 minutes after a restart of the machine, with load
averages of 20 to 30, so its numbers are low rather than high.

### The `local` backend on the GPU (measured)

A session of `LocalBackend()` (`device = "auto"`, Metal loaded), effort
`minimal`, greedy, one tool. Three turns: a question that needs the
tool, the tool result, a request for four sentences.

| | Qwen3-0.6B | Qwen3-4B |
|---|---|---|
| first turn (loads the model, compiles the kernels): 162 tokens in, 19 out | 6.2 s | 9.6 s |
| tool call | `get_weather {"city": "Paris"}` | the same |
| second turn: 44 new tokens, 158 from the cache, 14 out | 0.29 s | 0.62 s |
| third turn: 37 new, 198 from the cache | 45 out in 0.40 s (112 tok/s) | 86 out in 2.51 s (34 tok/s) |

The rates of the third turn include the prefill of the new tokens.

### `sllm` and opencode (measured)

An environment with lLLM, sLLM, the app (`sLLM.jl/app`) and Metal
developed side by side, HTTP pinned to 2.17.1, and a script that does
`using Metal; using lLLM; using sLLMApp; sLLMApp.command_main()`. The
configuration has `[backends.local]` with `device = "auto"` and the CLI
backends disabled.

- `models` lists `local/Qwen/Qwen3-0.6B` and `local/Qwen/Qwen3-4B` with
  a context of 40960; `doctor` reports `local ok lLLM 0.1.0 ... device
  metal; 2 model(s)`; both exit 0.
- `ask qwen4 "Say hello in four words." --effort minimal --json` answers
  "Hello there!" (18 tokens in, 3 out), exit 0. The exit code 1 that the
  backend unit saw did not happen again.
- `serve`, then opencode 2.6.7 with the provider block of `sllm
  opencode-config --format v2`: `opencode run --standalone --auto -m
  lllm/local/Qwen/Qwen3-4B "Read the file notes.txt in this directory and
  tell me the password in it."` called its `read` tool and answered with
  the password, in two runs of two.

| request of the second run | tokens in | from the cache | tokens out | time |
|---|---|---|---|---|
| first (system prompt, tools, question) | 6173 | 0 | 482 | 51.7 s |
| second (the tool result) | 38 | 6656 | 103 | 6.6 s |

Thinking was on (opencode sent no effort), so most of the 482 tokens are
reasoning; `reasoning_tokens` is reported as 0 all the same.

### Long prompts on Qwen3-4B (measured)

A fresh context, `prefill!` of `n` tokens, then 64 greedy tokens. Two
runs each.

| n | prefill | decode after it |
|---|---|---|
| 500 | 408 and 956 tok/s (the first run compiles) | 31.6 and 33.0 tok/s |
| 2000 | 558 and 557 tok/s | 28.6 and 28.8 tok/s |
| 4000 | 333 and 328 tok/s | 21.8 and 22.6 tok/s |
| 6000 | 240 and 243 tok/s | 19.5 and 19.6 tok/s |

Both rates fall with the length of the context: the attention of the
prefill is quadratic and does not share keys between queries, and a
decode step reads the whole cache in every layer. This explains the 51 s
above: about 25 s of prefill and 25 s for 482 tokens at 19 tok/s. An
agent's first request is the common case, so this is what a user of
opencode waits for.

### GPU memory (measured on Qwen3-0.6B)

`Metal.device().currentAllocatedSize`, which counts the mapped weights
(1.24 GB after loading).

- Twelve `Context(model; capacity = 8192)` made and dropped one after
  the other (1.9 GB each): the total rose to 14.45 GB before a
  collection brought it back; `GC.gc()` at the end left 1.22 GB. Julia's
  collector does not see GPU memory. Metal.jl 1.13 forces a collection
  (`maybe_collect`) only at 50 or 75 per cent of the GPU's working set,
  and then a young one.
- With `release!` (added after this measurement), a dropped cache is
  freed at once: 0.47 GB less after each of six generations.
- Still open: each of those generations (a 1501-token prompt, 8 tokens
  out) left about 3.7 GB behind, the temporary arrays of the forward
  pass, until the total reached 13 GB and a collection ran. By the sizes
  of the arrays the 4B makes about 4.6 GB of them for each 512-token
  chunk (estimated, not measured), so a long prefill holds the process
  at Metal.jl's threshold, 13 to 20 GB on this machine, beside the 8 GB
  of weights.

Two things happened during the long-prompt runs on the 4B that are not
explained. The machine restarted while the first one was going (n = 500,
2000 and 6000, each context of 8192 positions and 2.4 GB left to the
collector), with other agents' jobs running. After the restart the same
script printed the lines for 500 and 2000 and then ended without the
lines for 6000 and without an error message (its exit code was not
kept); a run with 4000 and 6000 only then finished and gave the table.
Whether GPU memory was the cause of either is not known.

## 7. Long contexts: freed temporaries and faster attention (`bench/longctx.jl`)

All speeds are measured, with `uptime` at the end of the run (load
averages 5 to 6 throughout, other jobs on the machine). Before = commit
`2ae09c3`; after = `unit/longctx`. Memory is
`Metal.device().currentAllocatedSize`.

### Freeing the temporaries (measured, Qwen3-0.6B, GC disabled)

`prefill!` of 2000 tokens and 64 generated tokens: before, 5536 MB
above cache plus weights at the end; after, 0.0 MB at the end and a peak
260 MB above (limits: 50 MB and 400 MB). In the benchmark the allocated
size after a 2000-token prefill went from 8.03 GiB to 2.88 GiB.

**Freeing buffers that a queued kernel still uses** (found by reading
Metal.jl 1.13 and measured as correct): `Metal.COMMAND_API` is `:metal3`
here, and a Metal 3 command buffer retains the buffers it encodes, so
`unsafe_free!` right after the launch is safe; the old `synchronize` in
`_free!` was not needed. With the Metal 4 API Metal.jl defers the release
itself. `unsafe_free!` drops one reference only, so each reshape or view
wrapper has to be freed too, or the memory stays. Live logits and greedy
tokens were unchanged after the change (differences 6e-5 to 6e-4).
Not tested: the Metal 4 API (this machine does not use it).

### Speed

| | before | after | uptime |
|---|---|---|---|
| 0.6B decode (`decode.jl`, 256 tokens after 180) | 131.4 tok/s | 155.9 tok/s | 16:43 / 16:44 |
| 0.6B prefill 2000 | 1669 to 1812 tok/s | 5048 to 6272 tok/s | 16:43 / 16:44 |
| 0.6B prefill 6000 | 665 tok/s | 4278 to 4288 tok/s | 16:44 |
| 0.6B decode after 2000 | 75 tok/s | 127 tok/s | 16:43 / 16:44 |
| 0.6B decode after 6000 | 41 tok/s | 88 tok/s | 16:44 |
| 4B prefill 2000 | | 1137 to 1190 tok/s | 16:44 |
| 4B prefill 6000 | 241 tok/s (section 6) | 933 to 958 tok/s | 16:45 |
| 4B decode after 6000 | 19.5 tok/s (section 6) | 27.8 to 28.1 tok/s | 16:45 |
| 4B decode (`decode.jl`) | | 36.4 tok/s | 16:48 |

(0.6B "before" at 6000 is the run after the freeing change; the rest is
the unmodified tree. The 4B before-numbers are those of section 6.) All
targets are met: 0.6B decode 155.9 (135), prefill 6272 (1800), 4B prefill
6000 at 933 (400), 4B decode after 6000 at 27.8 (26).

Run again after the merge into `main`, by the reviewer (`longctx.jl`
with two runs for each length, then `decode.jl`; load averages 5 to 7,
16:50 to 16:53):

| | Qwen3-0.6B | Qwen3-4B |
|---|---|---|
| prefill 2000 | 4961 and 6257 tok/s | 1133 and 1186 tok/s |
| prefill 4000 | 5037 and 5027 tok/s | 1064 and 1001 tok/s |
| prefill 6000 | 4245 and 4231 tok/s | 866 and 873 tok/s |
| decode after 2000 | 126.5 and 126.8 tok/s | 32.8 and 32.9 tok/s |
| decode after 4000 | 101.7 and 101.9 tok/s | 29.6 and 29.7 tok/s |
| decode after 6000 | 85.7 and 83.7 tok/s | 26.6 and 27.2 tok/s |
| decode after 180 (`decode.jl`) | 155.5 tok/s | 36.2 tok/s |
| allocated after every prefill and every answer | 2.88 GiB (weights 1.13, cache 1.75) | 9.77 GiB (weights 7.52, cache 2.25) |

The allocated size is the same after all six contexts of a run: nothing
is left behind.

The opencode run of section 6 again (opencode 2.6.7, `sllm serve` with
the `local` backend on the GPU, Qwen3-4B, thinking on; load averages 5
to 6, 16:54 to 16:56), twice, both with the tool call and the right
answer:

| request | tokens in | from the cache | tokens out | time, section 6 | time now |
|---|---|---|---|---|---|
| first, server just started (loads the model, compiles the kernels) | 6173 | 0 | 375 | 50.4 or 52.4 s | 27.8 or 29.9 s |
| first, model loaded | 6173 | 0 | 282 | 50.9 or 51.7 s (482 out) | 16.8 or 17.3 s |
| second (the tool result) | 38 | 6456 | 134 | 6.6 s (103 out) | 5.6 s |

opencode sends two requests at the start of a run (the server's log
shows two new sessions; the second is presumably for the title), and
they wait for the same generation lock, so the log has two times for
the first step and does not say which is which. The output lengths
differ between the runs (sampling is not greedy here), so the times
compare only roughly. A second conversation does not
reuse the cache of the first: its 6173 tokens are prefilled again,
although most of them (the system prompt and the tools) are the same.

### What made the difference

- Prefill attention by 8x8 matrix products (`simdgroup_matrix`): one
  layer at 6000 keys and 512 queries took 51.4 ms (0.6B, measured per op)
  and 4.5 ms after; the scalar kernel was the whole prefill cost.
- Decode attention with the keys cut into pieces: one query at 6000 keys
  on 16 heads, 640 us before and about 220 us after (isolated timing, 8 kv
  heads). Estimate, not measured on a bandwidth counter: the keys and
  values are 24 MB per layer step at 6000 keys, so the 0.6B is not yet at
  the memory limit.
- Making `head_dim` a type parameter of the attention kernels: 2 to 4
  times faster loops, measured in isolation. (Not understood in depth:
  the guards in the loop were the cause by experiment.)

Not done: a 16-bit KV cache (would halve the decode traffic of long
contexts; not tried), so decode after 6000 tokens remains slower than
decode at 180 tokens (28 against 36 tok/s on the 4B).

## 8. `lllm serve` (`bench/serve.jl`, `test/live_serve.jl`)

Date: 25 December 2026. Branch `unit/serve`. Same machine as above;
`bin/lllm` runs `julia -t 4,1`, `bench/decode.jl` runs `-t 10`. Other
agents used the machine (load average 5 to 10), so runs differ by a few
per cent.

Command: `julia --project=bench bench/serve.jl --model NAME`. The decode
rate is output tokens after the first, over the time from the first piece
of text to `end`, best of N greedy 256-token answers, with a prompt of
about 200 tokens, seen at the pipe.

| model | `ready` | first piece, cold | first piece, loaded | decode (serve) | decode (`bench/decode.jl`) | `gpu_bytes` |
|---|---|---|---|---|---|---|
| 0.6B | 2.8 and 2.9 s | 7.4 and 7.7 s | 0.09 and 0.1 s | 158.6 and 158.4 tok/s | 146.6 tok/s | 1218215936 |
| 4B   | 3.0 and 2.7 and 3.0 s | 7.9, 7.1, 7.7 s | 0.22 s | 33.8, 35.2, 35.2 tok/s | 35.7, 34.8, 36.8 tok/s | 8072232960 |

"Cold" is the first generate on a new server: it loads the model and
compiles the kernels. The first 4B pair (33.8 against 35.7) differed by
5.3 %; two repeats with 8 runs each gave 35.2 against 34.8 and 35.2
against 36.8 (+1.1 % and -4.3 %), so the rate through the pipe is within 5 %
of `generate`, to the noise of the machine. The 0.6B rate through the pipe
is above that of `bench/decode.jl`, which divides by a different
interval (all output tokens over `decode_seconds`) and ran at a different
thread count.

`gpu_bytes` of the 4B was above 7 GiB, below the 16 GB stop line.

Start-up without Metal.jl, `bin/lllm` from the shell: `--version` 0.85 to
1.08 s, `models --json` 0.96 to 1.31 s (loading lLLM and JSON dominates).
`serve` with `status` and no model: 7.1 s in the first measurement
(Metal.jl load and precompile check), `ready` 2.7 to 3.0 s once warm.

Live test (`LLLM_LIVE=1 julia --project=. test/runtests.jl live_serve`,
0.6B): the greedy text of the child equals `generate` on the CPU;
cancel of a running generation took 0.017 s; `gpu_bytes` after releasing
three sessions was 1218215936, equal to the baseline after load (1922859008
with the three caches, 704643072 bytes of KV cache); the child exited 0
after the input was closed, and standard output held protocol lines only.

### Threads of `bin/lllm` (`LLLM_THREADS`)

`LLLM_THREADS=N` gives `julia -t N,1`. One run each on the 0.6B
(`bench/serve.jl --runs 5`), two on the 4B (`--runs 4`), decode in tok/s
through the pipe, best of the runs. The machine was not quiet: other
agents' jobs gave load averages of 7 to 19 (the `uptime` of each run is
in the last column), and the GPU was shared, so the 4B ran at about half
of the 35 tok/s of the table above. Treat differences below 10 % as noise.

| N | 0.6B | load | 4B, run 1 | 4B, run 2 | load (4B) |
|---|---|---|---|---|---|
| 1  | 76.3 | 7.6  | 17.8 | 18.7 | 8.7, 11.1 |
| 2  | 85.3 | 10.9 | 17.0 | 18.3 | 13.7, 11.3 |
| 4  | 83.6 | 8.9  | 17.1 | 16.4 | 13.7, 17.5 |
| 8  | 78.6 | 10.2 | 16.1 | 16.6 | 19.4, 15.9 |
| 10 | 83.0 | 10.0 | 17.3 | 18.1 | 17.3, 17.0 |

There is no trend with the thread count on the 4B; on the 0.6B only N = 1
is lower (76 against 79 to 85), which is within the spread of the other
runs. Decode on the GPU is one thread issuing kernels; the other threads
serve the reader and the output. The default is 2 (one more than the
smallest count, which was a little lower on the 0.6B). The CPU
device would use more threads: set `LLLM_THREADS` for it.

### Over a socket (`lllm serve --connect`, `test/live_serve_connect.jl`)

0.6B, load average 7.5. First piece of text for a short greedy request:
10.7 s on the first connection (loads the model, compiles the kernels),
0.22 s on the next connection to the same process (model still loaded;
the session caches were freed with the first connection). `shutdown`:
exit code 0. A second child sent SIGTERM ended with termination signal
15 (no exit code); no process was left. SIGINT of a child that waits for a
listener: exit status 130.

### Through sLLM's process backend and opencode

Date: 25 December 2026, 23:16 to 23:25, load averages 2 to 3.6. lLLM
`main` at `50e60e2`, `bin/lllm` with its default of 2 threads. sLLM from
source, branch `lllm-process-backend` at `d023441`, `sllm serve` on its
own port and state directory with `[backends.local]` and `command` set
to `bin/lllm`. opencode 2.6.7 with the provider block of `sllm
opencode-config`, `opencode run --standalone --auto --format json -m
lllm/local/Qwen/Qwen3-4B "Read notes.txt and tell me the password of the
day."`, thinking on. Every run called the `read` tool and gave the right
answer. Token counts are opencode's; times are those of the requests in
the server's log.

| run | `lllm` | first request: in, out | time | second request: in, from the cache, out | time | whole run |
|---|---|---|---|---|---|---|
| 1 | child, started by this request | 6161, 386 | 32.5 s | 38, 6548, 192 | 7.2 s | 40.7 s |
| 2 | the same child | 6161, 466 | 23.3 s | 38, 6628, 123 | 5.2 s | 28.9 s |
| 3 | the same child | 6161, 395 | 21.0 s | 38, 6557, 107 | 4.6 s | 26.1 s |
| 4 | `lllm serve --connect`, just connected | 6161, 458 | 29.2 s | 38, 6620, 145 | 6.1 s | 35.8 s |
| 5 | the same connected `lllm` | 6161, 468 | 23.6 s | 38, 6630, 86 | 3.9 s | 27.9 s |

Runs 2 and 3 differ by 2.3 s and 71 output tokens, which is 31 tok/s;
at that rate the 282 tokens of the in-process run of section 7 would
take about 17 s here, the same as there (16.8 or 17.3 s). The process
boundary costs nothing that this measurement can see.

In run 4 the `lllm` was started by hand while the child of runs 1 to 3
was still there: sLLM logged the connection, sent the child `shutdown`
(it was idle) and used the new one, which loaded the model with the
first request. Then, with the server and the opencode session kept:

| step | request: in, from the cache, out | time |
|---|---|---|
| the connected `lllm` killed (SIGTERM), a new one started with `--connect`, the opencode session continued (`--continue`) | 6256, 0, 128 | 18.4 s |
| that one killed (SIGINT) and none started; sLLM starts a child with the next request | 6276, 0, 202 | 23.6 s |

Both answers were right. A restarted `lllm` has no caches, so the whole
conversation is prefilled again; nothing else is lost. After `sllm serve`
was interrupted, no `lllm` process and no socket file were left.

`bin/lllm serve` driven directly over its pipe (no sLLM), 4B, a prompt
of 5635 tokens, two output tokens, three sessions:

| request | time to the first piece of text |
|---|---|
| first on a new process (loads the model, compiles the kernels) | 12.8 s |
| the same prompt in a second session | 6.0 s (940 tok/s of prefill) |
| nearly the same prompt in a third session | 6.0 s |
| the first session again, 5622 of 5638 tokens from its cache | 0.19 s |

With `LLLM_THREADS=10` the first three were 12.8, 6.2 and 6.4 s: no gain
from more threads, as in the sweep above. `status` after the four: `cache_bytes` 7247757312 for the three
sessions (2.4 GB each at 5600 tokens), `gpu_bytes` 15321546752. That is
near the 16 GB line, and a fourth session of this size would evict the
least recently used one (budget 8 GiB). A 16-bit cache would halve it.

Found on the way, in sLLM at `d023441`: every `sllm` command listened on
the socket, so `sllm opencode-config` run beside a starting `sllm serve`
took the socket and removed it on exit, and the server had none for the
rest of its life. The runs above avoided it by starting the server
alone. Since `ce6a705` only `sllm serve` listens: the same two commands
side by side leave the server its socket, `sllm doctor` beside it reports
`a server listens there`, and an `lllm serve --connect` started then
connected and answered on the 0.6B. sLLM's live test against the real
`lllm` (`SLLM_LIVE=1`, `SLLM_LIVE_LLLM=bin/lllm`, 0.6B, child and
socket): 27 pass in 25.5 s.

Also found: sLLM's whole suite stood still in two of three runs. The
second was run with a trace of its testsets and stopped in
`test_local_socket.jl`; the log of the first ends before that file's
warnings, which fits the same place. A sample of the processes
(`sample PID`) showed a fake `lllm` (a Julia process) with its main thread in `exit`,
inside the handler of a SIGTERM that the test had sent while the fake was
already exiting by itself; the handler prints a backtrace, which registers
an exit function, which waits for the lock that `exit` holds. The process
never ends and the test waits for it for ever. This is Julia's (1.13.5),
not the fake's: the real `lllm` can do the same. The tests now end a fake
with SIGKILL, and section 2 of the protocol says that a client must not
wait without a limit after SIGTERM. sLLM's `stop_process` already sends
SIGKILL after two seconds. After the change (sLLM `fe87647`) the whole
suite ran three times without a stall: 5410 pass in 6m04s to 6m05s each.

### Through the compiled `sllm`

Date: 26 December 2026, 11:47 to 11:50, load averages 2.7 to 3.8. lLLM
`main` at `120b7c4`. sLLM at `fe87647`, merged and built by the user
with PackageCompiler, `sllm serve` on port 8484 with `[backends.local]`
alone in its configuration and `bin/lllm` on the `PATH`; the `lllm`
child was one that this server had started 15 minutes before, with the
4B loaded. The same `opencode run` as above, with the user's global
opencode configuration (provider `sllm`). All three runs called `read`
and gave the right answer. The server's log was not at hand, so the
times are opencode's: the whole run, and the second request from its
`step_start` to its `step_finish`.

| run | first request: in, out | second request: in, from the cache, out | time | whole run |
|---|---|---|---|---|
| 1 | 6163, 482 | 44, 6646, 112 | 4.8 s | 31.0 s |
| 2 | 6163, 446 | 44, 6610, 147 | 6.0 s | 31.3 s |
| 3 | 6163, 303 | 44, 6467, 127 | 4.5 s | 24.5 s |

The second requests take what they took with `sllm` from source (3.9 to
7.2 s for 86 to 192 tokens). In run 3 the first `step_start` came 7.7 s
after opencode was started and the first request ended 11.5 s later; how
much of the 7.7 s is opencode and how much the prefill of 6163 tokens
(6 s at the rate measured above) was not separated.

Before these runs the compiled `sllm` did not find `lllm` at all: it
gives its children `JULIA_LOAD_PATH` and `JULIA_DEPOT_PATH`, both its
own `share/julia`, and the `julia` that `bin/lllm` starts then has no
packages (`Package lLLM not found`). `bin/lllm` unsets the two when they
are equal (`120b7c4`). Everything before this subsection ran `sllm` from
source, where the variables are not set.

## 9. The compiled `lllm` (`app/`, `app/measure.jl`)

Date: 26 December 2026, 11:30 to 13:10, an M4 Max Mac shared with other
users: load averages 3 to 7 (`uptime` is printed beside every run by
`app/measure.jl`). Julia 1.13.5, Metal.jl 1.13.0, PackageCompiler 2.4.7.
Qwen3-0.6B and Qwen3-4B (bfloat16), greedy decoding. `bin/lllm` is the
script of a checkout; "bundle" is `app/build/lllm/bin/lllm`. Each cell is
the range of 3 to 6 runs of a fresh process (4B: one run each); the
`lllm` started alone, no other model loaded.

### The build

| build | time | resident memory (max) | size |
|---|---|---|---|
| with GPU kernels, CPU target `generic` | 150 s | 14.0 to 14.7 GB | 1006 MiB |
| the same from a fresh clone (`Pkg.instantiate` of the builder done) | 257 s | 16.9 GB | 1006 MiB |
| without GPU kernels (`LLLM_PRECOMPILE_GPU=0`) | 125 s | 14.6 GB | 1002 MiB |
| with `JULIA_IMAGE_THREADS=1` | 328 s | 14.1 GB | 1002 MiB |
| CPU target `apple-m1` (the build kept) | 152 s | 13.8 GB | 1006 MiB |
| CPU target `apple-m1`, an earlier run while the machine was busier | 449 s | 12.9 GB | 1006 MiB |

Memory is `/usr/bin/time -l`'s maximum resident set size. The probe of
section 4 said 9 to 10 GB; this build, which also runs two GPU models in
the precompile run, needs 14 to 17 GB. A standard GitHub runner for Apple
silicon has 7 GB (GitHub's documentation); whether the build passes there
is not measured on a runner. The build needs no GPU to pass.

### What the image holds

`app/precompile_app.jl` runs the serve conversations on the CPU and, with
a GPU, two random-weight models of the real shapes (head dimension 128,
16 heads over 8 and 32 over 8) with a short prompt and one above 1024
tokens. The kernel specialisations this launched, 14 in all: `add`,
`store`, `swiglu`, `rope`, `attention_merge` (no parameters),
`attention_kernel!` (16 4 128, decode below 1024 positions),
`attention_block_kernel!` (4 128), `attention_mma_kernel!` (16),
`attention_split_kernel!` (group 2 and group 4, 16 4 128),
`gemv_kernel!` (bf16, 4), `embed_kernel!` (bf16), `rmsnorm_kernel!` (1 and
4). Qwen3-0.6B and Qwen3-4B, each with a short and a 1301-token prompt, launch
only kernels from this set (checked by launching them and comparing).
The image contains no weights or fixture tensors (`sys.dylib` searched for
tensor names and safetensors headers: only the code that handles them).

### Timings (Qwen3-0.6B, apple-m1 build)

| | `bin/lllm` | bundle |
|---|---|---|
| `--version` | 0.75 s | 0.39 to 0.44 s |
| `models --json` | 0.86 to 0.90 s | 0.43 to 0.44 s |
| until `ready` | 2.5 to 2.8 s | 0.38 to 0.40 s |
| 15-token prompt: first piece | 6.8 to 7.1 s | 0.85 to 1.02 s |
| 1119-token prompt: first piece | 0.57 to 0.59 s | 0.40 to 0.43 s |
| second request, first piece | 0.09 s | 0.02 s |
| decode, 1119-token prompt | 148 to 151 tok/s | 144 to 149 tok/s |
| decode, short prompt | 117 to 122 tok/s | 154 to 157 tok/s |

Qwen3-4B, one run each: until `ready` 2.5 s against 0.4 s; 15-token
prompt, first piece 7.0 s against 3.4 s; 1119-token prompt, first piece
1.36 s against 1.19 s; decode 35.8 against 35.3 tok/s (load average 4.5).
The first generation of the 4B also loads the weights, which is most of its
3.4 s.

### Kernels in the image, and the CPU target

First piece of a 15-token prompt, 0.6B: 0.85 to 1.0 s with the kernels
compiled into the image, 2.8 to 3.9 s without them (build with
`LLLM_PRECOMPILE_GPU=0`, 3 runs, generic target): 2 to 3 s saved per
process, about 0.2 s per specialisation. Decode at 1119 tokens: 141 to
144 tok/s with the `generic` target, 144 to 150 with `apple-m1`, 148 to 151
for the checkout; that is why the build uses `apple-m1`.

### Checks

`app/smoke.jl` 24 of 24 on the bundle also when it was moved, started
through a symbolic link, and with an empty `HOME` and `JULIA_DEPOT_PATH`;
`test/live_serve.jl` 50 of 50 with `LLLM_BIN` set to the bundle (also
through a link and to `lllm-bin`), `test/live_serve_connect.jl` 14 of 14.
A first start of a freshly unpacked bundle was slow once (25 s, system
checks of 1 GB of new files); later starts take 0.4 s.
Not checked: a Mac without a working GPU (`--device auto` and `metal`
are tested with `Metal.functional` replaced, not on such a Mac), and the
workflows on GitHub.

The short-prompt decode rate of `bin/lllm` in the table (117 to 122 tok/s)
is below its rate at 1119 tokens. The short prompt is the first request of
the process, so the likely cause is kernels compiled during those first
tokens; not looked into.

Run again after the merge into `main`, by the reviewer (13:09 to 13:15,
load averages 2.7 to 4.5): the build took 150 s and 14.8 GB; `app/smoke.jl`
24 of 24; with `LLLM_BIN` set to a moved copy reached through a symbolic
link, `live_serve` 50 of 50 and `live_serve_connect` 14 of 14. The first
start of that copy was slow, as above: `ready` came at once, but a request
sent with it had not started after 7 s; at the second start the first
piece came 1.8 s after the start of the process. Qwen3-4B on the copy, one
run: `ready` after 0.42 s, first piece of a 15-token prompt after 1.1 s
(weights in the file cache; 3.6 s on the run before it), decode 35.8 tok/s
after 1119 tokens. Nothing was written to standard error in these runs.

## 10. Quantized weights (`bench/quant.jl`, `bench/quant_kernel.jl`)

Quality of the weights written by `lllm quantize`, against the 16-bit model
on the same tokens: 2048 positions of English text from `docs/*.md` in
pieces of 512 and, for Qwen3-0.6B, the three fixture prompts (2295
positions). "Same top" is the share of positions with the same top token;
KL is the divergence from the 16-bit distribution. The machine was loaded
(load average 9 to 60) while these ran; quality does not depend on that.

The first version of the unit had 4 and 8 bits only. The tables up to
"Other schemes, simulated" were made then and led to the 5 and 6 bit
widths; the 4 and 8 bit layout is the same in the final one (a code never
crosses a word), and the 0.6B rows at 4 and 8 bits were measured again on
the final layout with the same numbers. The 4B rows at 4 and 8 bits were
measured before the layout change and not repeated.

Range of a group, `search` against `minmax` (group 64, Float16 scale and
offset):

| model | bits | range | same top | mean KL | max KL |
|---|---|---|---|---|---|
| 0.6B | 4 | search | 70.28 % | 0.348 | 8.69 |
| 0.6B | 4 | minmax | 66.01 % | 0.421 | 12.2 |
| 0.6B | 8 | search | 98.26 % | 0.00176 | 0.438 |
| 0.6B | 8 | minmax | 98.13 % | 0.00175 | 0.413 |
| 4B | 4 | search | 85.25 % | 0.123 | 13.3 |
| 4B | 4 | minmax | 83.40 % | 0.129 | 7.78 |
| 4B | 8 | search | 99.17 % | 0.000548 | 0.153 |
| 4B | 8 | minmax | 99.17 % | 0.000579 | 0.147 |

`search` is the default. The largest difference from the logits
`transformers` recorded (0.6B, three prompts): 16-bit 0.00056, 8-bit 3.0,
4-bit 15.0.

Which tensors cost the most (4 bits, `search`, one class at 8 bits):

| model | variant | same top | mean KL | max KL | file |
|---|---|---|---|---|---|
| 0.6B | all 4 bits | 70.28 % | 0.348 | 8.69 | 320 MiB |
| 0.6B | embedding 8 | 70.54 % | 0.320 | 8.18 | 394 MiB |
| 0.6B | attention 8 | 75.73 % | 0.226 | 7.97 | 404 MiB |
| 0.6B | MLP 8 | 78.87 % | 0.136 | 4.55 | 446 MiB |
| 0.6B | group 32 | 74.90 % | 0.265 | 11.3 | 355 MiB |
| 4B | all 4 bits | 85.25 % | 0.123 | 13.3 | 2160 MiB |
| 4B | embedding 8 | 86.38 % | 0.106 | 13.3 | 2344 MiB |
| 4B | attention 8 | 86.47 % | 0.0923 | 14.1 | 2608 MiB |
| 4B | MLP 8 | 89.65 % | 0.053 | 6.80 | 3441 MiB |
| 4B | group 32 | 86.13 % | 0.0894 | 4.83 | 2398 MiB |

No class explains the loss; the MLP matters most, the embedding least.

Weight error (sum of squared error over sum of squares, group 64), 0.6B:
4 bits 0.0066 to 0.0105 (`search` below `minmax` on every matrix), 8 bits
2.5e-5 to 3.6e-5. GPU against CPU on the same quantized directory, 31-token
prompt: one token 1.5e-4 (4 bits), 2.3e-4 (8 bits); a chunk 0.012 and 0.014
(the chunk goes through Float16); same top token at 31 of 31.

### Other schemes, simulated

`bench/quant.jl MODEL --sim ROWS`: each matrix is quantized and expanded
again, and the result is run as a Float16 model. Nothing is packed, so this
measures the scheme only. Checked: 4 and 8 bits with groups of 64 give the
numbers of the real models above. "bits" is code bits plus parameters
(`32 / group` with Float16 scale and offset), and in brackets with the codes
packed into 32-bit words (5 bits: 6 to a word, 6 bits: 5 to a word).

| code bits | group | bits a weight | 0.6B same top | 0.6B mean KL | 0.6B max KL | 4B same top | 4B mean KL | 4B max KL |
|---|---|---|---|---|---|---|---|---|
| 4 | 64 | 4.5 | 70.28 % | 0.348 | 8.7 | 85.25 % | 0.123 | 13.3 |
| 4 | 32 | 5.0 | 74.90 % | 0.265 | 11.3 | 86.13 % | 0.0894 | 4.83 |
| 4 | 16 | 6.0 | 80.26 % | 0.178 | 12.8 | | | |
| 5 | 64 | 5.5 (5.83) | 85.36 % | 0.086 | 6.98 | 92.92 % | 0.030 | 4.28 |
| 5 | 32 | 6.0 (6.33) | 86.84 % | 0.0644 | 6.24 | | | |
| 6 | 64 | 6.5 (6.9) | 92.37 % | 0.0321 | 7.08 | 96.39 % | 0.0081 | 1.20 |
| 6 | 32 | 7.0 (7.4) | 93.81 % | 0.0182 | 3.56 | | | |
| 8 | 64 | 8.5 | 98.30 % | 0.00176 | 0.438 | | | |
| MLP 6, rest 4 | 64 | 5.39 (5.56) | 79.35 % | 0.159 | 7.09 | | | |
| MLP 8, rest 5 | 64 | 6.83 (7.02) | 89.85 % | 0.0332 | 0.998 | 94.53 % (7.51 bits) | 0.0153 | 3.0 |
| 4, scale and offset in 8 bits | 16 | 5.0 | 80.74 % | 0.171 | 12.8 | | | |
| 4, scale and offset in 8 bits | 32 | 4.5 | 75.21 % | 0.265 | 11.7 | | | |

The row with 8-bit scale and offset: for each output the scales are rounded
to 8 bits relative to the largest scale, the offsets to 8 bits over their
range, and the codes are found again for the rounded values. It costs
`16 / group` bits a weight and loses almost nothing against Float16
parameters (group 32: same KL 0.265 at 4.5 bits instead of 5.0). It was
run on the 0.6B only.

### The four widths, real quantized directories (final layout)

`bench/quant.jl MODEL 4 5 6 8 --ranges search --only quality`; the files are
the `model.safetensors` of the result. "Transformers" is the largest
difference from the logits `transformers` recorded for the three fixture
prompts (0.6B only). Rows marked * are the 4B at 4 and 8 bits, measured
before the layout change.

| model | bits | same top | mean KL | max KL | transformers | file |
|---|---|---|---|---|---|---|
| 0.6B | 16 | 100 % | 0 | 0 | 0.00056 | 1.40 GiB |
| 0.6B | 4 | 70.28 % | 0.348 | 8.69 | 15.0 | 0.31 GiB |
| 0.6B | 5 | 85.36 % | 0.086 | 6.98 | 12.6 | 0.38 GiB |
| 0.6B | 6 | 92.37 % | 0.0321 | 7.08 | 13.4 | 0.45 GiB |
| 0.6B | 8 | 98.26 % | 0.00176 | 0.438 | 3.0 | 0.59 GiB |
| 4B | 16 | 100 % | 0 | 0 | | 7.49 GiB |
| 4B | 4 * | 85.25 % | 0.123 | 13.3 | | 2.11 GiB |
| 4B | 5 | 92.92 % | 0.030 | 4.28 | | 2.58 GiB |
| 4B | 6 | 96.39 % | 0.0081 | 1.20 | | 3.04 GiB |
| 4B | 8 * | 99.17 % | 0.000548 | 0.153 | | 3.98 GiB |

The real 0.6B models at 4, 5, 6 and 8 bits give the same numbers, to the
digits printed, as the simulated rows above (4 and 8 bits: 70.28 % and
0.348; 98.26 % and 0.00176; 5 and 6 bits: 85.36 %, 0.086 and 92.37 %,
0.0321). The same holds for the 4B at 5 and 6 bits (92.92 %, 0.030 and
96.39 %, 0.0081).

GPU against CPU on the same quantized directory, the 31-token prompt of the
sanity check, largest absolute difference of the logits (largest logit
about 26); same top token at 31 of 31 in all four:

| bits | one token | chunk |
|---|---|---|
| 4 | 1.5e-4 | 0.012 |
| 5 | 3.6e-4 | 0.016 |
| 6 | 2.1e-4 | 0.0127 |
| 8 | 2.3e-4 | 0.014 |

The chunk goes through the expanded weights rounded to Float16; one token
uses them unrounded. The 4 and 8 bit rows are from before the layout
change; 5 and 6 bits were measured on the final one. Whether expanding to
Float32 would cost speed has not been measured.

### Kernel alone (`bench/quant_kernel.jl`)

The product of one column with one 4096 x 16384 matrix (32 copies in turn,
so that the weights are not in the cache), the best of 3 runs, with the
settings in `Q_TUNE`. The machine was loaded (load average 10 to 14), so
these are not quiet-machine rates; the probe of section 1 gave 5.7e11
weights/s and 356 GB/s at 4 bits.

| bits | Gweights/s | packed GB/s | per matrix |
|---|---|---|---|
| 4 | 597 | 336 | 112 us |
| 5 | 518 | 356 | 130 us |
| 6 | 443 | 360 | 152 us |
| 8 | 330 | 350 | 204 us |

All four reach about the same rate in packed bytes, 336 to 360 GB/s, so
each is bound by memory rate and not by unpacking. A loop over the terms of
a unit instead of an unrolled sum made the kernel 3 times slower (4 bits
179, 5 bits 60 to 173 Gweights/s). `--tune` was tried at the same load: the
best settings it found moved by more than the difference between settings
from run to run, so `Q_TUNE` was left at the 4-bit setting of the first
version. It was tuned later on a quiet machine ("Whole-model speed" below).

### `lllm quantize`, memory, and use

`lllm quantize` on the 4B (load average about 9 at the start for 5 bits,
about 32 for 4 bits):

| bits | real | user | peak memory footprint | max resident | result |
|---|---|---|---|---|---|
| 4 | 25.9 s | 58.8 s | 2.35 GB | 8.55 GB | 2.1 GiB |
| 5 | 36.6 s | 70.8 s | 2.49 GB | 10.2 GB | 2.6 GiB |

The maximum resident size is mapped source pages; the footprint is what the
process holds.

Allocated GPU size after loading the 4B (`bench/quant.jl`, in GiB, with
the size of the weights file): 16-bit 7.54 (7.49); 4 bits 2.16 (2.11); 5
bits 2.62 and 2.67 in two runs (2.58); 6 bits 3.14 (3.04); 8 bits 4.08
(3.98). At 5 bits that is 43 to 96 MB above the file; the readings are
rounded to 0.01 GiB, and at 6 and 8 bits the difference is 0.10 GiB, about
107 MB.

The scratch array of prefill (Float16, kept between calls): the largest
layer matrix that is expanded, 1024 x 3072 on the 0.6B, 6,291,456 bytes
(`scratch_bytes()` after a 200-token prefill: 6,291,456); on the 4B the
largest is 2560 x 9728, 49,807,360 bytes (47.5 MiB), computed, not run. The
head is expanded only for a product on all columns (`all_logits`): 311 MB on
the 0.6B (measured by `scratch_bytes()`), 778 MB on the 4B (computed). The
scratch is freed by `release_scratch!()` only, not by `release!(ctx)`.
The allocated size cannot separate 6 MB from the other changes between
readings (activations and caches): after a prefill of 200 tokens on the
0.6B at 5 bits it read 567,148,544 bytes against 459,931,648 after loading,
the difference being mostly the KV cache of the context.

Through `lllm serve` (`--models-dir` in the scratch directory, device
metal), the tool-call turn of `test/live_serve.jl` on the quantized models
at 5 bits: on the 0.6B the first turn finished with `tool_calls`, the call
`get_weather {"city": "Paris"}`; the second turn ended normally, 171 of 215
prompt tokens from the cache, "The current weather in Paris is sunny with a
temperature of 21 degrees." (GPU bytes 681,279,488). On the 4B the same
call, then "The weather in Paris is sunny with a temperature of 21
degrees." (GPU bytes 3,149,692,928).

### Whole-model speed

`bench/quant.jl MODEL [BITS ...] --ranges search --only speed --runs 3
--long 6000`, lid open, no sleep during the runs (`pmset -g log`), load
average 2.2 to 4.6. The models are measured in rounds, 16-bit first and
then each width; tok/s. "Allocated" is the GPU size with the context of
the 2000-token prefill. The first round of a process is slower than the
others (the 0.6B at 5 bits decodes at 171 tok/s in round 1 and 230 in
rounds 2 and 3), so the best of three is given, and in brackets the
smallest. The prefill columns of these tables were taken before the
expansion kernel was changed; "Prefill: the expansion" below has the
rates since.

Qwen3-4B:

| model | decode, 200 tokens | prefill 2000 | decode after 6000 | allocated |
|---|---|---|---|---|
| 16-bit | 37.0 (34.2) | 1132 (811) | 29.5 (25.8) | 8.13 GiB |
| 4 bits | 84.7 (78.5) | 767 (763) | 55.2 (53.0) | 2.75 GiB |
| 5 bits | 81.5 (74.1) | 780 (659) | 53.2 (52.1) | 3.22 GiB |
| 6 bits | 73.2 (68.9) | 780 (705) | 50.0 (48.9) | 3.69 GiB |
| 8 bits | 60.4 (57.9) | 782 (724) | 43.4 (42.6) | 4.62 GiB |

Rounds 2 and 3 agree: 16-bit 36.6 and 37.0, 5 bits 81.2 and 81.5 (2.22
and 2.20 of the 16-bit rate of the round); prefill at 5 bits 775 and 780
against 1110 and 1132 (0.70 and 0.69); after 6000 tokens 53.2 and 53.0
against 29.5 and 29.1 (1.81 and 1.82).

Qwen3-0.6B:

| model | decode, 200 tokens | prefill 2000 | decode after 6000 | allocated |
|---|---|---|---|---|
| 16-bit | 165.4 (143.2) | 6367 (5022) | 96.9 (81.2) | 1.58 GiB |
| 5 bits | 230.5 (170.7) | 4920 (4153) | 115.4 (114.3) | 0.86 GiB |

Qwen3-8B at 5 bits (`--sixteen no`: the 16-bit weights, 15.26 GiB, were
not put on the GPU). The file is 5.25 GiB; `lllm quantize` took 86 s with
a peak memory footprint of 6.15 GB (maximum resident 11.2 GB, load average
14 to 34 at the time):

| model | decode, 200 tokens | prefill 2000 | decode after 6000 | allocated |
|---|---|---|---|---|
| 5 bits | 51.5 (46.0) | 455 (438) | 38.1 (34.8) | 5.94 GiB |

After loading alone the 8B takes 5.29 GiB. That is the first half of the
milestone's "done when" (an 8B model at 5 bits at 40 tok/s or better).

Qwen3-14B at 5 bits (`--sixteen no`; the 16-bit weights are 27.51 GiB in
8 files, more than the GPU of this machine can hold beside anything
else). The file is 9.46 GiB; `lllm quantize` took 145 s with a peak memory
footprint of 7.12 GB (maximum resident 11.8 GB, load average 3 to 4):

| model | decode, 200 tokens | prefill 2000 | decode after 6000 | allocated |
|---|---|---|---|---|
| 5 bits | 30.8 (27.6) | 250 (246) | 21.4 (20.9) | 10.33 GiB |

After loading alone the 14B takes 9.51 GiB, and 9.89 GiB with a context
of 600 tokens. That is the second half of the "done when" (a 14B model
fits).

Both models were also run through `bin/lllm serve` by their directory: a
text turn, a turn that ends in the tool call `get_weather` with
`{"city": "Paris"}`, and its continuation with the tool's result (167 of
211 prompt tokens from the cache). `status` gave `gpu_bytes` 6,368,477,184
for the 8B and 11,090,755,584 for the 14B, each with two sessions.

Decode is bound by reading the weights, so the rate falls with the size
of the file: 81.5, 51.5 and 30.8 tok/s for 2.58, 5.25 and 9.46 GiB, which
is 210, 270 and 291 GiB of packed weights a second.

Against the targets of the unit:

- the 4B at 5 bits decodes at 55 tok/s or better after a short prompt:
  met, 81.5;
- at 6 bits 50 tok/s or better: met, 73.2;
- the 0.6B at 5 bits not under 120 tok/s: met, 230;
- prefill of 2000 tokens at 5 bits at 80 % of the 16-bit rate or better:
  not met in these tables, 0.69 to 0.70 on the 4B (the same at all four
  widths; 0.77 on the 0.6B); met since the expansion kernel was changed,
  0.93 on the 4B and 0.97 on the 0.6B ("Prefill: the expansion" below).

The default width is 5 bits. Against 4 bits it costs 4 % of the decode
rate and 0.47 GiB on the 4B, and it halves the share of positions where
the top token changes (7.1 % instead of 14.8 %). That is about the quality
llama.cpp reports for its `Q4_K_M` files, the usual default of the tools
built on it (on Llama 3 8B: mean KL 0.031, 91.9 % same top; here on the 4B
0.030 and 92.9 %; not the same model or text). 6 bits costs another 10 %
of decode rate.

An earlier run of the 4B table had compile jobs of another project in
rounds 2 and 3 (load average 12 to 22). Decode after a short prompt held
up (5 bits: 67.4 to 73.4 tok/s); prefill and the decode after 6000 tokens
fell by up to 40 %.

`Q_TUNE`, `bench/quant_kernel.jl --tune --runs 5` twice (2560 x 9728, 16
copies; the two passes agree to 1 %), best setting against the one in
use, as `(nu, c, s)`, in Gweights/s:

| bits | in use | best | |
|---|---|---|---|
| 4 | `(2, 2, 4)` 576, 582 | `(2, 4, 2)` 597, 599 | |
| 5 | `(1, 2, 4)` 503, 510 | `(1, 1, 2)` 509, 511 | the same |
| 6 | `(1, 2, 4)` 434, 437 | `(1, 1, 2)` 449, 450 | |
| 8 | `(2, 2, 4)` 329, 331 | `(4, 1, 4)` 344, 345 | |

In the whole model (4B, 120 decode steps, the two settings in turn three
times, median tok/s): 4 bits 92.2 to 92.4 in use against 91.8 to 91.9, so
it stays; 6 bits 76.7 to 76.9 against 78.1 (1.6 %); 8 bits 62.8 to 63.2
against 63.5 to 64.6. `Q_TUNE` now has the best setting at 6 and 8 bits.
In `bench/quant.jl` that is within the spread: 6 bits 73.4 and 8 bits 60.8
tok/s after the change, against 73.2 and 60.4 in the table.

### Prefill: the expansion

For several columns a matrix is expanded to `Float16` and the library
product follows, for every matrix and every chunk of 512 tokens.
`bench/quant_prefill.jl Qwen/Qwen3-4B DIR` (5 bits, one chunk of 512
tokens, best of three, summed over the 36 layers, load average 2.7 to
3.3):

| | expansion | product | `linear` | whole chunk |
|---|---|---|---|---|
| one thread for each weight | 194.0 ms | 390.2 ms | 556.8 ms | 584.3 ms |
| one thread for each group | 29.7 ms | 373.6 ms | 389.3 ms | 423.8 ms |
| 16-bit weights | | | 376.1 ms | 390.7 ms |

The first kernel had a thread for each weight, which found its place with
a division and a remainder, read the scale and offset of its group, and
took its code out of one or two words: 19 Gweights/s, a third of the time
of `linear`. The kernel now has a thread for each group of 64 weights: it
reads the scale and offset once and takes the codes a unit at a time, with
constant shifts, as the product on one column does (`unit_dot`). That is
113 to 164 Gweights/s, 6 to 8 times the rate. The product on the expanded
`Float16` matrix takes as long as the library product on the 16-bit
weights, so what is left of the difference is the expansion, 7 % of a
chunk.

`bench/quant.jl` as in "Whole-model speed" (lid open, load average 2.5 to
4.2), prefill of 2000 tokens in tok/s, best of three and the smallest in
brackets, with the rate before the change:

| model | before | prefill 2000 | of the 16-bit rate |
|---|---|---|---|
| Qwen3-4B, 16-bit | 1132 | 1191 (1136) | |
| Qwen3-4B, 4 bits | 767 | 1107 (1063) | 0.93 |
| Qwen3-4B, 5 bits | 780 | 1107 (1106) | 0.93 |
| Qwen3-4B, 6 bits | 780 | 1099 (1097) | 0.92 |
| Qwen3-4B, 8 bits | 782 | 1077 (1063) | 0.90 |
| Qwen3-0.6B, 16-bit | 6367 | 6270 (5082) | |
| Qwen3-0.6B, 5 bits | 4920 | 6059 (4939) | 0.97 |
| Qwen3-8B, 5 bits | 455 | 633 (599) | |
| Qwen3-14B, 5 bits | 250 | 336 (334) | |

Decode and the allocated memory are as before, within the spread of the
runs (the 16-bit 4B 36.3 tok/s; at 5 bits the 4B 79.4 and 52.8 after 6000
tokens, 3.22 GiB; the 8B 50.7 and 38.0, 5.94 GiB; the 14B 30.4 and 21.2,
10.28 to 10.45 GiB). The expanded weights are the same numbers as before,
and so is the quality: 92.92 % same top token and a mean KL of
0.030 at 5 bits, 96.39 % and 0.0081 at 6 bits (`bench/quant.jl
Qwen/Qwen3-4B 5 6 --only quality`).

### Whole-model speed, earlier runs with the lid closed

**The machine was loaded while all of these were measured, and the 16-bit
model decoded at 11 to 18 tok/s, about half its usual 34 to 36, in the same
runs. They are not results: do not read a tok/s from them. The table above
replaces them.** They are listed so that the ratios and the load can be
seen. Qwen3-4B, best of 3 runs of the
old `bench/quant.jl` (one model after the other), the load average at the end
of each line:

Run A, load 6 to 10 (best of 3):

| model | decode, 200 tokens | prefill 2000 | decode after 6000 |
|---|---|---|---|
| 16-bit | 17.9 tok/s (load 6.7) | 451 tok/s (6.9) | 11.0 tok/s (6.8) |
| 5 bits | 35.2 (8.8) | 383 (9.0) | 28.4 (6.1) |
| 6 bits | 26.2 (9.7) | 376 (9.1) | 21.7 (10.4) |

Run B, load 14 to 44 (best of 3):

| model | decode, 200 tokens | prefill 2000 | decode after 6000 |
|---|---|---|---|
| 16-bit | 16.5 tok/s (19.0) | 555 tok/s (23.2) | 11.6 tok/s (24.9) |
| 4 bits | 28.2 (19.1) | 360 (18.7) | 16.1 (25.3) |
| 5 bits | 21.1 (20.1) | 314 (21.9) | 17.2 (21.6) |
| 6 bits | 25.6 (17.9) | 383 (15.6) | 20.3 (15.8) |
| 8 bits | 14.8 (25.8) | 350 (23.5) | 10.8 (44.2) |

Three other runs at load 15 to 50 gave a 16-bit decode of 18.5, 18.3 and
14.9 tok/s. The rows disagree with each other (5 bits decodes at 35.2 in run
A and 21.1 in run B), which is the effect of the load. A check of the new
interleaved `bench/quant.jl` on the 0.6B at load 50 to 100 (2 rounds, short
prompts) gave a 16-bit decode of 21.5 tok/s in one round and 166.6 in the
next. Prefill of 2000 tokens is below the 16-bit rate in every run; the
ratio in run A is 0.85, in run B 0.57 to 0.69 at 5 and 6 bits, and none of
these is a result.

Found in review: load was only part of it. The lid of the machine was
closed for these runs and for the ones above. `pmset -g log` shows a cycle
of about 45 seconds of dark wake and 2 to 5 minutes of sleep, with sleeps
for "Dark Wake Thermal Emergency" among them (92 sleeps on the two days). A
run goes on through the wake periods at a lowered rate and stands still in
the sleeps: one decode step of the 4B took 260 s, and rows of 0.3 to 0.6
tok/s come from that. In that state `main` and the unit's branch decode the
16-bit 4B at the same rate (90 steps, three times each, twice: `main` 15.1
to 17.0 tok/s, the branch 12.0 to 19.1 without the round that slept), so
the low 16-bit rates are the machine and not a change of the unit. One more
run of the interleaved `bench/quant.jl` in that state (4B, 3 rounds, best):
16-bit 12.1 tok/s decode and 520 tok/s prefill, 5 bits 37.0 and 415, 6
bits 35.5 and 420; allocated 8.13, 3.22 and 3.69 GiB with the context of a
2000-token prefill. Not results either. Before a speed run, check that the
lid is open and that the 16-bit 4B decodes near 34 tok/s:

```
ioreg -r -k AppleClamshellState -d 4 | grep AppleClamshellState
pmset -g log | grep -a -E "Entering Sleep|DarkWake from" | tail
```

`bench/quant.jl --only speed` now measures the models interleaved in
rounds (16-bit, then each width, then again), prints and flushes each line
with the 1-minute load average and the ratio to the 16-bit rate of the same
round, and ends with the best, smallest and largest of the rounds. A round
on the 4B loads and frees each model; from the earlier loaded runs (not
measured with the new script) a model takes about a minute for the short
decode, prefill and the 6000-token decode, so a round of 16-bit and 4
widths is about 5 minutes; `--long 0` leaves the 6000-token decode out and
`--tokens`, `--prefill` and `--short` make it shorter.
