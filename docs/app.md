# The compiled `lllm`

`lllm` is the process that runs the models (`docs/protocol.md`). From a
checkout it is `bin/lllm`, a script that needs Julia. This document is
about the other form: a self-contained directory made with
PackageCompiler, with Julia, lLLM and Metal.jl inside. It is the same
command (`lllm serve`, `lllm models`, `lllm --version`), it starts in
about half a second instead of two to eight, and a Mac without Julia can
run it. It needs an Apple silicon Mac for the GPU; the models are not part
of it.

## Install from a release

Releases are at <https://github.com/JBlaschke/lLLM.jl/releases>. Each has
`lllm-macos-aarch64.tar.gz` and a `.sha256` file.

```sh
shasum -a 256 -c lllm-macos-aarch64.tar.gz.sha256
tar -xzf lllm-macos-aarch64.tar.gz -C ~/Applications     # any directory
ln -s ~/Applications/lllm/bin/lllm ~/.local/bin/lllm     # a directory on PATH
lllm --version
```

Keep the directory whole: `bin/lllm` finds the rest relative to itself, also
through the symbolic link. The directory can be moved.

A file that a browser downloads carries the quarantine attribute, and
macOS then asks (or refuses) at the first start of a program that is not
signed with a Developer ID. The archive is not signed (below). Take the
attribute off the unpacked directory:

```sh
xattr -dr com.apple.quarantine ~/Applications/lllm
```

Files downloaded with `curl` or `gh release download` do not carry it. The
first start of a new copy takes longer (8 to 25 s were seen) while the
system checks the files; later starts do not.

No Julia is needed. The bundle also contains Julia and the packages it was
built from (lLLM, Metal.jl and their dependencies), each under its own
licence; lLLM's own licence is in `share/licenses/lLLM` when the repository
had a `LICENSE` file at the time of the build.

## Where the models are

The compiled `lllm` reads models at run time and never downloads one. It
looks in the Hugging Face cache: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`. `lllm models` lists what it finds;
`--models-dir DIR` names another cache directory. A `generate` request may
also name a directory that holds `config.json`, `model.safetensors` and
`tokenizer.json`.

## Threads

`bin/lllm` is a small shell script; the compiled program is `bin/lllm-bin`
beside it. The script sets `JULIA_NUM_THREADS` to `${LLLM_THREADS:-2},1`
(two default threads and one interactive, as `bin/lllm` of a checkout) and
starts `lllm-bin`. The interactive thread is what answers `status` and
`cancel` while a generation runs. The GPU decode rate does not depend on
the number of threads (`docs/measurements.md`, section 8). Started without
the script, Julia 1.13 gives the program one default and one interactive
thread, and the protocol tests pass that way too; the script is kept for
`LLLM_THREADS` and so that both forms of the command run the same way.

## Use with sLLM

In sLLM's configuration the local backend starts `lllm` from the `PATH`;
to name the bundle instead:

```toml
[backends.local]
command = "/Users/you/Applications/lllm/bin/lllm"
```

sLLM is itself a compiled Julia application and gives its children its own
`JULIA_LOAD_PATH` and `JULIA_DEPOT_PATH`. The bundle works with both set
(they are added to, not replaced; `test/live_serve.jl` has a test for it).

## Build from source

Needs an Apple silicon Mac, Julia 1.13, about 16 GB of free memory and
5 minutes. Two commands, from the repository root:

```sh
julia --project=app/builder -e 'using Pkg; Pkg.instantiate()'
julia --project=app/builder app/build.jl [<output dir>]
```

The result is `<output dir>/lllm` (default `app/build/lllm`, ignored by
git), about 1 GB. Check it, with no GPU and no model:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. app/smoke.jl app/build/lllm/bin/lllm
```

`app/smoke.jl` runs the command from another directory with `HOME` and
`JULIA_DEPOT_PATH` pointing at empty directories: `--version`, `models
--json`, a wrong command line (exit code 2) and a `serve --device cpu`
conversation on a small model it makes itself. The live tests run against
a bundle with `LLLM_BIN=<bundle>/bin/lllm LLLM_LIVE=1 julia --project=.
test/runtests.jl live_serve`.

What the build reads: the packages of `app/` (the `lLLM` of this checkout
and Metal.jl; PackageCompiler is only in `app/builder`), and, for the
precompile run, `test/fixtures/tiny-tokenizer`. It makes small models with
random weights in a temporary directory and deletes them; no downloaded
model is needed and none is read. The precompile run (`app/precompile_app.jl`)
drives `lLLM.main` the way a client does (`--version`, `models --json`, a
conversation with a text turn, a reasoning turn, a tool call and its
continuation, `status`, `cancel`, `release`, `shutdown`), on the CPU. If
`Metal.functional()`, it then runs two models with the real kernel shapes
(head dimension 128, bfloat16, 16 heads over 8 and 32 over 8, the
Qwen3-0.6B and the Qwen3-4B), each with a short prompt and a prompt above
1024 tokens, so that the GPU kernels are compiled into the image
(`docs/measurements.md`, section 9). A GPU that is absent or fails does
not fail the build: the output says "GPU part skipped" or "GPU part failed"
and the image has no kernels, which costs a first generation about 2 s.
`LLLM_PRECOMPILE_GPU=0` leaves the GPU part out on purpose.

The image is compiled for the `apple-m1` CPU target (PackageCompiler's
default on arm64 is `generic`, which was 6 % slower in decode at long
context); `LLLM_CPU_TARGET` changes it.

The command line of `lllm` is `lLLM.main`; `app/src/lLLMApp.jl` adds the
choice of device. `--device auto` uses the CPU, after a warning, when
`Metal.functional()` is false; `--device metal` then exits with code 1;
`--device cpu` never calls Metal.jl. Standard output is claimed before
anything else, so that only protocol lines reach it.

## How a release is made

1. Set `version` in `Project.toml` (it is what `lllm --version` prints and
   what `ready` reports) and commit it.
2. Tag the commit `v<version>` (`v0.1.0` for `0.1.0`) and push the tag.
3. `.github/workflows/release.yml` runs on the tag: it fails at once if the
   tag is not `v` plus the version in `Project.toml`; then, on an Apple
   silicon runner, it installs Julia 1.13, builds the bundle, runs
   `app/smoke.jl` on it, packs `lllm-macos-aarch64.tar.gz` with its
   `.sha256`, uploads both as a workflow artifact and attaches them to the
   GitHub release of the tag. A run started by hand from the Actions tab
   does the same without the tag check and without the release.
4. The runner is `macos-latest`, or the label in the repository variable
   `LLLM_RELEASE_RUNNER`. The build needs 14 to 17 GB of memory on the
   development Mac; GitHub documents 7 GB for the standard Apple silicon
   runner. Whether that runner can build it was not tried; if it cannot,
   set the variable to a larger runner.

`.github/workflows/ci.yml` runs the offline suite on Linux and macOS, on
Julia 1.11 and the current release, for pushes to `main` and pull requests.
The workflows had not run when this was written; the comments at the top of
each file say what was checked.

## Not done

- Signing with a Developer ID and notarisation: the archive is unsigned;
  see the quarantine attribute above.
- Other platforms: Linux and Intel Macs. The GPU back end is Metal, and
  the build was made and checked on Apple silicon only.
- A command to download a model.
- `--trim` and a smaller image: the bundle is about 1 GB, of which most is
  Julia's image, Metal.jl's compiler libraries and their artifacts.
