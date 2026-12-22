# Benchmarks

All numbers below are measured on real Dectris Eiger detector frames across the
12-case matrix (`silicon` and `ceo2` at `2162 x 2068`; `thaumatin` at
`4371 x 4150`, in `uint16` and `uint32`, with masked pixels set to `0` or
`max-1`). Throughput is reported in **GB/s of raw uncompressed pixels** and
**frames per second (fps)**.

!!! note "These are kernel timings, not end-to-end throughput"
    Every figure on this page is the time of the GPU kernels working on data that
    is **already in GPU memory** and whose result stays there. Nothing here
    includes reading the file, moving compressed data to the GPU (PCIe upload,
    DMA from a NIC or storage), or copying results back. The timer is a host
    wall-clock around the encode or decode call plus a synchronise, so it also
    includes launch overhead, but no data transfer.

    A real pipeline is limited by the slowest of: storage or network, the PCIe
    link (or whatever DMA path feeds the GPU), and the kernels measured here.
    Those depend on your machine and on how the kernels are wired into the
    reader or writer. See [Streaming overlap](#decoder-streaming-overlap-benchstream_pipelinepy)
    below for one measured example, and
    [`bslz4_to_sparse`](https://github.com/jonwright/bslz4_to_sparse), where a
    framework integration is on the
    [`slabitz-decoder` branch](https://github.com/jonwright/bslz4_to_sparse/tree/slabitz-decoder),
    ready to be merged.

    **Why better-compressing data is faster.** GB/s and fps are counted against
    the *uncompressed* size, but the kernels' work scales with the *compressed*
    size and with the number of tokens, not with the raw pixel count. Highly
    compressible frames (`silicon`, ratios of 70x to 540x) are mostly long runs
    of zeros: the decoder reads very few input bytes, and most of the output is
    written by wide fills and copies. Poorly compressible frames (`ceo2` u16,
    2.3x) have many short literals and matches, so each output byte costs more
    parsing, table lookups and irregular copies. `u32` is faster per byte than
    `u16` for the same reason: the extra high bytes are almost all zero, so the
    compressed size grows far less than the raw size.

## Run on your GPU

```bash
# 12-case matrix on real detector data (device-resident encode + decode)
SLABITZ_EXAMPLES=/path/to/examples python3 bench/docs_matrix.py --reps 5

# Quick synthetic self-contained check
python3 examples/bench_simple.py --frames 8 --shape 1024 1024 --reps 5   # PYTHONPATH=. in a checkout
```

---

## NVIDIA L40S (`sm_89`, 142 SMs)

Measured with `bench/docs_matrix.py --reps 5 --max-batch-mb 1000` (device-resident
`encode_device` and `decode_device`, median of 5 repetitions after warmup, LZ4 `56 KiB`
blocks, ZSTD `248 KiB` blocks; 9,802,679,040 bytes verified byte-exact). Run on an idle
L40S, 16 frames per call except `thaumatin u32` at 14 to stay under the 1 GiB per call limit.

| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `silicon` | `u16` | `mask0` | 16 | 68.9x / 289.1x | 111.85 GB/s (12,509) | 167.45 GB/s (18,726) | 63.70 GB/s (7,123) | 94.87 GB/s (10,610) |
| `silicon` | `u16` | `maskmax-1` | 16 | 44.5x / 160.5x | 106.35 GB/s (11,893) | 153.70 GB/s (17,188) | 54.70 GB/s (6,117) | 71.47 GB/s (7,993) |
| `silicon` | `u32` | `mask0` | 16 | 106.8x / 542.3x | 157.13 GB/s (8,786) | 166.62 GB/s (9,317) | 110.31 GB/s (6,168) | 141.00 GB/s (7,884) |
| `silicon` | `u32` | `maskmax-1` | 16 | 75.0x / 303.5x | 140.80 GB/s (7,873) | 161.26 GB/s (9,017) | 93.68 GB/s (5,238) | 123.09 GB/s (6,883) |
| `ceo2` | `u16` | `mask0` | 16 | 2.3x / 2.6x | 60.56 GB/s (6,773) | 98.80 GB/s (11,049) | 32.05 GB/s (3,584) | 36.49 GB/s (4,080) |
| `ceo2` | `u16` | `maskmax-1` | 16 | 2.3x / 2.6x | 55.92 GB/s (6,254) | 92.34 GB/s (10,326) | 31.38 GB/s (3,509) | 31.35 GB/s (3,506) |
| `ceo2` | `u32` | `mask0` | 16 | 4.6x / 5.1x | 101.26 GB/s (5,662) | 134.98 GB/s (7,547) | 61.04 GB/s (3,413) | 85.83 GB/s (4,799) |
| `ceo2` | `u32` | `maskmax-1` | 16 | 4.5x / 5.1x | 89.77 GB/s (5,020) | 129.37 GB/s (7,234) | 54.26 GB/s (3,034) | 76.83 GB/s (4,296) |
| `thaumatin` | `u16` | `mask0` | 16 | 24.3x / 74.8x | 86.65 GB/s (2,394) | 160.76 GB/s (4,442) | 64.80 GB/s (1,791) | 121.19 GB/s (3,349) |
| `thaumatin` | `u16` | `maskmax-1` | 16 | 21.8x / 64.2x | 88.69 GB/s (2,451) | 154.56 GB/s (4,271) | 60.72 GB/s (1,678) | 111.90 GB/s (3,092) |
| `thaumatin` | `u32` | `mask0` | 14 | 44.1x / 144.7x | 121.31 GB/s (1,676) | 169.05 GB/s (2,336) | 101.87 GB/s (1,408) | 144.35 GB/s (1,994) |
| `thaumatin` | `u32` | `maskmax-1` | 14 | 40.0x / 124.3x | 124.03 GB/s (1,714) | 165.17 GB/s (2,282) | 91.02 GB/s (1,258) | 127.57 GB/s (1,763) |

Across the 24-cell [`pac`](https://github.com/jonwright/pac-zstd) detector matrix
(`8 KiB` and `248 KiB` blocks), GPU ZSTD produces **-0.78%** smaller total output
than [`pac-zstd`](https://github.com/jonwright/pac-zstd) (`35,271,603 B` vs
`35,548,484 B`), and GPU LZ4 is **byte-identical** to
[`pac`](https://github.com/jonwright/pac-zstd).

---

## NVIDIA Tesla V100 SXM2 (`sm_70`, Volta, 80 SMs, 32 GB, POWER9 host)

Measured with `bench/docs_matrix.py --reps 5 --max-batch-mb 1000` on an idle `p9gpu`
node, using the **PyPI `slabitz` 0.0.1 `ppc64le` wheel** (device-resident `encode_device`
and `decode_device`, median of 5 repetitions after warmup, LZ4 `56 KiB` blocks, ZSTD
`248 KiB` blocks; 9,802,679,040 bytes verified byte-exact). 16 frames per call except
`thaumatin u32` at 14.

| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `silicon` | `u16` | `mask0` | 16 | 68.9x / 289.1x | 55.54 GB/s (6,211) | 103.38 GB/s (11,561) | 30.88 GB/s (3,453) | 59.02 GB/s (6,601) |
| `silicon` | `u16` | `maskmax-1` | 16 | 44.5x / 160.5x | 48.71 GB/s (5,447) | 64.93 GB/s (7,261) | 26.15 GB/s (2,924) | 41.93 GB/s (4,689) |
| `silicon` | `u32` | `mask0` | 16 | 106.8x / 542.3x | 96.37 GB/s (5,388) | 120.83 GB/s (6,756) | 65.46 GB/s (3,660) | 93.95 GB/s (5,253) |
| `silicon` | `u32` | `maskmax-1` | 16 | 75.0x / 303.5x | 72.66 GB/s (4,063) | 96.03 GB/s (5,370) | 44.55 GB/s (2,491) | 72.32 GB/s (4,044) |
| `ceo2` | `u16` | `mask0` | 16 | 2.3x / 2.6x | 33.19 GB/s (3,712) | 70.37 GB/s (7,870) | 13.62 GB/s (1,523) | 26.80 GB/s (2,997) |
| `ceo2` | `u16` | `maskmax-1` | 16 | 2.3x / 2.6x | 30.52 GB/s (3,413) | 62.39 GB/s (6,977) | 12.74 GB/s (1,425) | 21.94 GB/s (2,454) |
| `ceo2` | `u32` | `mask0` | 16 | 4.6x / 5.1x | 58.77 GB/s (3,286) | 98.83 GB/s (5,526) | 23.28 GB/s (1,302) | 53.46 GB/s (2,989) |
| `ceo2` | `u32` | `maskmax-1` | 16 | 4.5x / 5.1x | 51.53 GB/s (2,881) | 87.37 GB/s (4,885) | 20.07 GB/s (1,122) | 46.14 GB/s (2,580) |
| `thaumatin` | `u16` | `mask0` | 16 | 24.3x / 74.8x | 48.18 GB/s (1,331) | 120.42 GB/s (3,328) | 28.91 GB/s (799) | 85.39 GB/s (2,360) |
| `thaumatin` | `u16` | `maskmax-1` | 16 | 21.8x / 64.2x | 47.34 GB/s (1,308) | 79.15 GB/s (2,187) | 26.57 GB/s (734) | 70.51 GB/s (1,949) |
| `thaumatin` | `u32` | `mask0` | 14 | 44.1x / 144.7x | 82.65 GB/s (1,142) | 126.74 GB/s (1,751) | 51.17 GB/s (707) | 104.67 GB/s (1,446) |
| `thaumatin` | `u32` | `maskmax-1` | 14 | 40.0x / 124.3x | 68.87 GB/s (952) | 106.42 GB/s (1,470) | 40.69 GB/s (562) | 80.69 GB/s (1,115) |

---

## NVIDIA A16 (`sm_86`, 10 SMs, 15 GB)

Measured with `bench/docs_matrix.py --reps 5` (device-resident `encode_device`
and `decode_device`, median of 5 repetitions after warmup, LZ4 `56 KiB` blocks,
ZSTD `248 KiB` blocks; 4,021,115,200 bytes verified byte-exact).

| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `silicon` | `u16` | `mask0` | 16 | 68.9x / 289.1x | 9.43 GB/s (1,055) | 33.80 GB/s (3,780) | 7.25 GB/s (811) | 23.75 GB/s (2,656) |
| `silicon` | `u16` | `maskmax-1` | 16 | 44.5x / 160.5x | 8.21 GB/s (918) | 21.29 GB/s (2,381) | 5.67 GB/s (634) | 14.65 GB/s (1,639) |
| `silicon` | `u32` | `mask0` | 11 | 106.8x / 542.3x | 15.38 GB/s (860) | 35.15 GB/s (1,965) | 12.89 GB/s (721) | 28.79 GB/s (1,610) |
| `silicon` | `u32` | `maskmax-1` | 11 | 75.0x / 303.5x | 12.28 GB/s (687) | 25.54 GB/s (1,428) | 8.94 GB/s (500) | 21.33 GB/s (1,193) |
| `ceo2` | `u16` | `mask0` | 16 | 2.3x / 2.6x | 4.72 GB/s (527) | 14.49 GB/s (1,621) | 2.68 GB/s (300) | 7.80 GB/s (872) |
| `ceo2` | `u16` | `maskmax-1` | 16 | 2.3x / 2.6x | 4.34 GB/s (486) | 12.02 GB/s (1,345) | 2.48 GB/s (278) | 6.12 GB/s (684) |
| `ceo2` | `u32` | `mask0` | 11 | 4.6x / 5.1x | 9.31 GB/s (521) | 20.47 GB/s (1,144) | 4.68 GB/s (262) | 12.54 GB/s (701) |
| `ceo2` | `u32` | `maskmax-1` | 11 | 4.5x / 5.1x | 7.94 GB/s (444) | 17.81 GB/s (996) | 4.19 GB/s (234) | 9.74 GB/s (545) |
| `thaumatin` | `u16` | `mask0` | 5 | 24.3x / 74.8x | 5.99 GB/s (166) | 26.31 GB/s (727) | 4.25 GB/s (118) | 15.08 GB/s (417) |
| `thaumatin` | `u16` | `maskmax-1` | 5 | 21.8x / 64.2x | 6.01 GB/s (166) | 19.93 GB/s (551) | 4.03 GB/s (111) | 11.94 GB/s (330) |
| `thaumatin` | `u32` | `mask0` | 2 | 44.1x / 144.7x | 10.44 GB/s (144) | 28.20 GB/s (390) | 7.67 GB/s (106) | 19.59 GB/s (271) |
| `thaumatin` | `u32` | `maskmax-1` | 2 | 40.0x / 124.3x | 9.57 GB/s (132) | 22.77 GB/s (315) | 6.55 GB/s (91) | 15.47 GB/s (214) |

---

## NVIDIA GTX 1050 Ti (`sm_61`, 6 SMs, 4 GB VRAM)

Measured with `bench/docs_matrix.py --reps 5` (device-resident `encode_device`
and `decode_device`, median of 5 repetitions after warmup, LZ4 `56 KiB` blocks,
ZSTD `248 KiB` blocks; 4,021,115,200 bytes verified byte-exact).

| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `silicon` | `u16` | `mask0` | 16 | 68.9x / 289.1x | 5.53 GB/s (618) | 21.46 GB/s (2,400) | 6.16 GB/s (688) | 17.36 GB/s (1,942) |
| `silicon` | `u16` | `maskmax-1` | 16 | 44.5x / 160.5x | 6.70 GB/s (749) | 9.34 GB/s (1,044) | 4.82 GB/s (539) | 12.67 GB/s (1,416) |
| `silicon` | `u32` | `mask0` | 11 | 106.8x / 542.3x | 11.99 GB/s (670) | 22.60 GB/s (1,264) | 10.90 GB/s (609) | 20.26 GB/s (1,133) |
| `silicon` | `u32` | `maskmax-1` | 11 | 75.0x / 303.5x | 8.66 GB/s (484) | 13.70 GB/s (766) | 5.57 GB/s (312) | 14.60 GB/s (816) |
| `ceo2` | `u16` | `mask0` | 16 | 2.3x / 2.6x | 4.11 GB/s (460) | 9.86 GB/s (1,103) | 2.20 GB/s (246) | 7.07 GB/s (791) |
| `ceo2` | `u16` | `maskmax-1` | 16 | 2.3x / 2.6x | 4.11 GB/s (460) | 7.71 GB/s (862) | 2.00 GB/s (224) | 5.67 GB/s (634) |
| `ceo2` | `u32` | `mask0` | 11 | 4.6x / 5.1x | 7.47 GB/s (418) | 14.34 GB/s (802) | 3.60 GB/s (201) | 8.40 GB/s (470) |
| `ceo2` | `u32` | `maskmax-1` | 11 | 4.5x / 5.1x | 5.24 GB/s (293) | 9.35 GB/s (523) | 3.05 GB/s (171) | 8.53 GB/s (477) |
| `thaumatin` | `u16` | `mask0` | 5 | 24.3x / 74.8x | 6.02 GB/s (166) | 13.36 GB/s (369) | 3.63 GB/s (100) | 13.96 GB/s (386) |
| `thaumatin` | `u16` | `maskmax-1` | 5 | 21.8x / 64.2x | 4.76 GB/s (132) | 9.51 GB/s (263) | 3.39 GB/s (94) | 10.83 GB/s (299) |
| `thaumatin` | `u32` | `mask0` | 2 | 44.1x / 144.7x | 9.60 GB/s (133) | 21.98 GB/s (304) | 7.43 GB/s (103) | 16.05 GB/s (222) |
| `thaumatin` | `u32` | `maskmax-1` | 2 | 40.0x / 124.3x | 5.34 GB/s (74) | 8.33 GB/s (115) | 5.38 GB/s (74) | 12.38 GB/s (171) |

---

## Experimental: centre and sparse blocks

What the two [experimental](api.md#experimental) ways to encode do to real frames, against
the ordinary bitshuffle-zstd: compression ratio, then encode / decode in GB/s. Measured on
an idle L40S with `bench/experimental.py`, `248 KiB` blocks and frames
as they are in their files; the centre is the median of each block, the background is 0, and blocks with more than 100
events in 1000 pixels are stored dense.

| Frames | bitshuffle-zstd | with a centre | sparse | sparse blocks |
|---|---|---|---|---:|
| `silicon` u16 | 288.4x, 63.8 / 111.3 | **323.6x**, 61.4 / 115.0 | 320.8x, 69.6 / 170.4 | 100% |
| `ceo2` u32 | 5.13x, 60.7 / 105.2 | **5.74x**, 44.8 / 89.4 | 5.13x, 48.8 / 92.1 | 1% |
| `thaumatin` u16 | 64.5x, 43.8 / 94.4 | **69.0x**, 39.1 / 99.7 | 62.7x, 44.6 / 89.1 | 90% |
| `big_eiger` u16 | 399.3x, 81.2 / 114.7 | **421.7x**, 83.2 / 116.7 | 375.7x, 61.6 / 143.5 | 92% |
| `Al2O3` u32 | **13.30x**, 58.4 / 84.0 | 12.49x, 46.2 / 76.6 | 13.28x, 42.0 / 72.9 | 4% |
| synthetic: noise of +-4 around 1024, u16 | 2.80x, 17.4 / 38.6 | **3.80x**, 20.1 / 36.9 | 2.80x, 16.5 / 38.1 | 0% |

Neither is better for everything. A centre helped in four of the five real datasets and lost
6% in one. Sparse blocks decode up to 1.5 times faster where nearly all pixels are 0
(`silicon`), but gave larger files for two datasets. Try both on your own data.

---

## Decoder Streaming Overlap (`bench/stream_pipeline.py`)

Measured on an idle Slurm L40S (16 frames/call, median of 7 reps, 2 contexts +
1 upload stream, 0 new device allocations after warmup):

| Dataset | Upload (ms) | Device Decode (ms) | Pipelined (ms) | `pipe / max(up, dev)` |
|---|---:|---:|---:|---:|
| `silicon_lz4` | 0.091 | 0.741 (~193 GB/s) | 0.513 | 0.692 |
| `silicon_zstd` | 0.032 | 2.615 (~55 GB/s) | 1.673 | 0.640 |
| `ceo2_lz4` | 2.350 | 1.711 (~167 GB/s) | 2.489 | 1.059 |
| `ceo2_zstd` | 2.187 | 5.046 (~57 GB/s) | 5.460 | 1.082 |
