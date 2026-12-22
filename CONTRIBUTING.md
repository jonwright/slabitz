# Building, testing and contributing

Bug reports and pull requests are welcome on
[GitHub](https://github.com/jonwright/slabitz). `pip install slabitz` needs none of what
follows. The notes for the coding agents that work on slabitz at ESRF, with the lessons
learnt about the kernels, are in [AGENTS.md](AGENTS.md).

## Build

You need x86_64 Linux, about 10 GB of disk, and for the tests an NVIDIA GPU with a CUDA
12 driver. [pixi](https://pixi.sh) provides the rest (compiler, CUDA 12.6, Python 3.12).
A script puts pixi, its cache and all temporary files in one directory of your choice:

```bash
WS=/path/to/workspace
mkdir -p $WS && git clone https://github.com/jonwright/slabitz $WS/slabitz
$WS/slabitz/tools/setup_workspace.sh --workspace $WS
. $WS/env.sh && cd $WS/slabitz

export CUDA_ARCH=sm_61        # your GPU: sm_50 Maxwell, sm_61 Pascal, sm_89 Ada ...
pixi run build                # the kernels for that GPU, and the library
PYTHONPATH=. pixi run python3 examples/quickstart.py
```

For the kernels of every GPU, which the wheel and `make install` need:

```bash
pixi run -e kepler build-sm35     # Kepler, with the CUDA 11.8 compiler
pixi run build-fatbins            # one file per kernel, all GPUs, in build/kernels
pixi run wheel                    # dist/slabitz-*.whl
pixi run make install PREFIX=/opt/slabitz
```

Without pixi: CUDA 12 with `nvcc`, a C compiler, `make`, `curl`, and Python 3
with numpy, h5py, hdf5plugin, bitshuffle and pytest. Then `tools/fetch_slangc.sh`,
`CUDA_ARCH=... python3 tools/build_all.py`, `make`.

The host library alone needs only a C compiler: `make`. (A conda compiler needs `patchelf`
too, to take its search path out of the library.)

## Test

```bash
pixi run test                 # the regression tests: "passed / failed / not run"
pixi run test-kernels         # one test per kernel
pixi run pytest               # the Python package
bash tools/sbz.sh lint        # the Python 2 and 3 subset
```

What the tests rely on:

- **A test that compares nothing fails.** Every script ends with `compared N bytes`, and
  N must not be 0.
- **"Not run" is not "passed".** A test without its input says NOT RUN. With
  `SLABITZ_REQUIRE_DATA=1` that is a failure.
- **Every GPU program runs under a timeout.** A mistake in a kernel can show up as a hang.

Some inputs are not in the repository:

| Variable | Contents |
|---|---|
| `SLABITZ_EXAMPLES` | Real detector files: the bslz4_to_sparse examples, Zenodo [10.5281/zenodo.23361659](https://doi.org/10.5281/zenodo.23361659), and thaumatin, Zenodo [2412270](https://zenodo.org/records/2412270). |
| `SLABITZ_SYNTH` | Synthetic files like them, made by `python3 -m tools.synth`. |
| `PAC_LIB` | `libpac.so` of [pac-zstd](https://github.com/jonwright/pac-zstd), the reference for the encoders. `SLABITZ_SKIP_EXTERNAL=1` leaves out the checks with its other programs. |

Pull requests get what can be checked without a GPU (`.github/workflows/`). Please say in
the pull request on which GPU you ran the rest.

### Speed

`bench/gate.py` times 218 cases and compares them with `bench/baselines/`. A change to
`src/` or `kernels/` needs that comparison, on an idle GPU of the baseline's kind; at
ESRF, `sbatch bench/slurm/gate.sbatch --compare`. A claim that something got faster needs
the whole table and not one case.

## The code

| Directory | |
|---|---|
| `include/`, `src/` | The C library: `sbz_cuda.c` calls the driver, `sbz_chain.c` queues the decoders, `sbz_encode.c` the encoders, `host_walk.c` reads zstd headers on the host. |
| `slabitz/` | The Python package, `ctypes` over the library. |
| `kernels/` | The GPU kernels, in Slang; code shared by several is in `kernels/lib/`. |
| `tests/`, `bench/` | Tests (listed in `tests/suite.txt`) and timing. |
| `tools/` | Build scripts, behind `tools/sbz.sh`. |
| `third_party/` | DirectStorage's zstd shaders and zstd's educational decoder, unchanged. |
| `docs/` | The user pages. `docs/history.md` tells how it was made; `docs/dev/` has the plan. |

**Library.** `build/libslabitz.so` exports the functions of `slabitz.h` and nothing else.
`build/libslabitz_internal.so` is the same code with the internal functions visible, for
the tests.

**Kernels.** `tools/build_all.py` compiles Slang to CUDA and each kernel to a file of its
own. It also writes `src/sbz_kernels_gen.h`, with the arguments of every kernel and an ID
made from the sources: the library refuses kernels with another ID. Commit that file when
you change a kernel. Never edit `third_party/` or generated `.cu` files; changes to the
DirectStorage code are in `tools/transform_ds_for_slang.py`.

**Python** runs unchanged on 2.7 and 3, in ASCII; `tools/sbz.sh lint` checks it.

**C** is C99, with only functions that a CUDA 6.5 driver has, or a fallback: Kepler cards
have no newer driver.

## Release

First check the wheel on each kind of GPU: `pixi run bash tests/check_wheel.sh WHEEL`, from
a clean checkout of the same version, installs it, tests it and writes `build/check_wheel.log`.

1. Set the version in `slabitz/__init__.py` and `include/slabitz.h`, and the date in
   `CHANGELOG.md`.
2. Start `.github/workflows/release.yml` by hand on GitHub (Actions, release, "Run
   workflow"): it builds and checks both wheels and publishes nothing.
3. Publish a GitHub release with the tag `v<version>`. `.github/workflows/release.yml`
   checks the tag, builds the x86_64 and ppc64le wheels, and uploads them.

If a function of the C API changed so that programs must be compiled again, change the
number in `libslabitz.so.0` too (`SOVERSION` in the `Makefile`, and `release.yml`).
