# bench

Probes and benchmarks. All need Metal.jl 1.13 or later (older versions are
5 to 11 times slower); `bench/Project.toml` requires it, and each probe
prints the Metal.jl version, device and thread count, and stops on an old
Metal.jl. Run from the repository root, once:

    julia --project=bench -e 'using Pkg; Pkg.instantiate()'

Results and discussion: `docs/measurements.md`. Times are wall clock on the M4 Max with everything precompiled; the first
run after `instantiate` adds the compilation of Metal.jl. Other work on the
machine adds noise; the probes take the best of 10 runs.

| Command | What | Time |
|---|---|---|
| `julia -t 10 --project=bench bench/feasibility_probe.jl` | library products, a plain Float16 kernel, launch cost | about 15 s |
| `julia -t 10 --project=bench bench/probe_q4.jl` | 4-bit product: the three fastest variants, group sizes 32 and 64, and the Float16 baselines | about 10 s |
| `julia -t 10 --project=bench bench/probe_q4.jl sweep` | all 4-bit variants tried (about 50 per group size) | about 25 s |
| `julia -t 10 --project=bench bench/probe_q4.jl <name> ...` | chosen variants; names are printed by `sweep`, for example `simd-u64-nw2-c1-s4-Float32` | 10 s |
| `julia -t 10 --project=bench bench/quant.jl MODEL [BITS ...] [--only quality\|speed] [--ranges search,minmax] [--dir DIR] [--runs 3] [--sixteen no] [--parts yes] [--sim SCHEMES]` | quantized models against 16-bit (section 10): quality (same top token, KL, from real quantized directories; `--sim` simulates schemes without a file format) and speed (decode, prefill, load, allocated memory, each beside `uptime`) | quality 1 to 4 min a width on the 4B; speed 3 to 5 min a width; the quantized models are written to `DIR` (default: a temporary directory), 0.3 to 4.3 GB each on the 4B |
| `julia -t 10 --project=bench bench/quant_kernel.jl [--bits 4,5,6,8] [--in 4096] [--out 16384] [--copies 32] [--tune]` | the quantized product of one column alone, for each width: weights and packed GB a second (the rate of section 1 for 4 bits); `--tune` tries other sizes of work (slow, and noisy on a loaded machine) | about 1 min; `--tune` about 20 min |
| `julia -t 10 --project=bench bench/quant_prefill.jl MODEL QDIR [T]` | a prefill chunk of a quantized model, for each kind of matrix: the expansion to Float16, the library product, both together, and the product on the 16-bit weights of MODEL | about 30 s for the 4B |
| `julia -t 10 --project=bench bench/probe_mmap.jl` | memory-mapped weights as `MtlArray` | about 15 s; writes and then deletes a 1.07 GB file under `/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/T/opencode/lllm-probes-scratch/`; needs about 1.5 GB of free disk |
| `julia -t 10 --project=bench bench/probe_bf16.jl` | product on bfloat16 weights | about 10 s |
| see below | Metal.jl in an executable built by PackageCompiler (`bench/app_probe/`) | build 2.5 to 4.5 min, 9 to 10 GB of memory, 1 GB of disk; run 3 s |

Variant names of `probe_q4.jl`: `simd-u<bits>-nw<N>-c<C>-s<S>-<acc>` is a
simdgroup-per-output kernel reading words of `<bits>` bits, `N` words per
lane and step, `C` outputs per simdgroup, `S` simdgroups per threadgroup,
accumulating in `<acc>`; `thread-32-t<T>-<acc>` is one thread per output
with `T` threads per group.

## app_probe

`bench/app_probe/` is a package `MetalAppProbe` with a `julia_main`, and
`build.jl` builds it as an application with `incremental = false`,
`filter_stdlibs = true` and a precompile execution file, as `sllm` is built.
PackageCompiler lives in its own environment, `bench/app_probe/build`. The
output goes outside the repository, and the build needs about 1 GB of disk
and 10 GB of memory; delete the output afterwards.

    julia --project=bench/app_probe -e 'using Pkg; Pkg.instantiate()'
    julia --project=bench/app_probe/build -e 'using Pkg; Pkg.instantiate()'
    OUT=/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/T/opencode/lllm-appprobe-build
    julia --project=bench/app_probe/build bench/app_probe/build.jl $OUT
    $OUT/MetalAppProbe/bin/MetalAppProbe            # exit status 0 and PASS
    $OUT/MetalAppProbe/bin/MetalAppProbe --novel=7  # new GPU code

Arguments of `build.jl` after the output directory: `incremental`,
`nofilter`. Results: `docs/measurements.md`, section 4.
