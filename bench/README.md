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
| `julia -t 10 --project=bench bench/probe_mmap.jl` | memory-mapped weights as `MtlArray` | about 15 s; writes and then deletes a 1.07 GB file under `/private/var/folders/_1/4wfvp9l93ln8l9rfqbv8qm_w0000gp/T/opencode/lllm-probes-scratch/`; needs about 1.5 GB of free disk |
| `julia -t 10 --project=bench bench/probe_bf16.jl` | product on bfloat16 weights | about 10 s |

Variant names of `probe_q4.jl`: `simd-u<bits>-nw<N>-c<C>-s<S>-<acc>` is a
simdgroup-per-output kernel reading words of `<bits>` bits, `N` words per
lane and step, `C` outputs per simdgroup, `S` simdgroups per threadgroup,
accumulating in `<acc>`; `thread-32-t<T>-<acc>` is one thread per output
with `T` threads per group.
