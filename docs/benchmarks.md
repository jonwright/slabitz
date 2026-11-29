# Benchmarks

All numbers below are measured on real Dectris Eiger detector frames across the
12-case matrix (`silicon` and `ceo2` at `2162 x 2068`; `thaumatin` at
`4371 x 4150`, in `uint16` and `uint32`, with masked pixels set to `0` or
`max-1`). Throughput is reported in **GB/s of raw uncompressed pixels** and
**frames per second (fps)**.

## Run on your GPU

```bash
# 12-case matrix on real detector data (device-resident encode + decode)
SLABITZ_EXAMPLES=/path/to/examples python3 bench/docs_matrix.py --reps 5

# Quick synthetic self-contained check
python3 examples/bench_simple.py --frames 8 --shape 1024 1024 --reps 5
```

---

## NVIDIA L40S (`sm_89`, 142 SMs)

- **Decode** columns: device-resident `pac-lz4/device` and `pac-zstd/async`
  from `bench/baselines/l40s.json` (16 frames/call, except `thaumatin u32`
  ZSTD at 14 frames/call to stay under the 1 GiB/call DS limit).
- **Encode** columns: `silicon_u16` and `ceo2_u32` (16 frames/call, `mask0`)
  from `docs/archive/dev/reports/T19-L40S-steps.md` Step 4 (`s6`). Remaining
  L40S encode cells (`—`) can be generated on an L40S with
  `gpu-run python3 bench/docs_matrix.py --max-batch-mb 1000`.

| Dataset | Dtype | Mask | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---|---:|---:|---:|---:|
| `silicon` | `u16` | `mask0` | 114.5 GB/s (12,800) | 176.2 GB/s (19,710) | 65.0 GB/s (7,273) | 112.7 GB/s (12,602) |
| `silicon` | `u16` | `maskmax-1` | — | 167.0 GB/s (18,677) | — | 97.1 GB/s (10,857) |
| `silicon` | `u32` | `mask0` | — | 181.1 GB/s (10,128) | — | 153.2 GB/s (8,564) |
| `silicon` | `u32` | `maskmax-1` | — | 176.2 GB/s (9,852) | — | 136.5 GB/s (7,630) |
| `ceo2` | `u16` | `mask0` | — | 120.9 GB/s (13,523) | — | 35.9 GB/s (4,012) |
| `ceo2` | `u16` | `maskmax-1` | — | 115.4 GB/s (12,905) | — | 30.1 GB/s (3,371) |
| `ceo2` | `u32` | `mask0` | 101.8 GB/s (5,694) | 153.1 GB/s (8,563) | 61.1 GB/s (3,419) | 71.5 GB/s (4,000) |
| `ceo2` | `u32` | `maskmax-1` | — | 148.7 GB/s (8,316) | — | 69.7 GB/s (3,899) |
| `thaumatin` | `u16` | `mask0` | — | 175.2 GB/s (4,841) | — | 127.0 GB/s (3,508) |
| `thaumatin` | `u16` | `maskmax-1` | — | 168.0 GB/s (4,642) | — | 122.7 GB/s (3,391) |
| `thaumatin` | `u32` | `mask0` | — | 180.1 GB/s (2,488) | — | 153.9 GB/s (2,127) |
| `thaumatin` | `u32` | `maskmax-1` | — | 174.6 GB/s (2,413) | — | 141.8 GB/s (1,959) |

Across the 24-cell `pac` detector matrix (`8 KiB` and `248 KiB` blocks), GPU
ZSTD produces **-0.78%** smaller total output than `pac-zstd` (`35,271,603 B` vs
`35,548,484 B`), and GPU LZ4 is **byte-identical** to `pac`.

---

## NVIDIA A16 (`sm_86`, Ampere, 15 GB)

Measured with `bench/docs_matrix.py --reps 5` (device-resident `encode_device`
and `decode_device`, median of 5 repetitions after warmup, LZ4 `56 KiB` blocks,
ZSTD `248 KiB` blocks; 4,021,115,200 bytes verified byte-exact).

| Dataset | Dtype | Mask | Batch | Ratio (LZ4 / ZSTD) | LZ4 Enc (GB/s, fps) | LZ4 Dec (GB/s, fps) | ZSTD Enc (GB/s, fps) | ZSTD Dec (GB/s, fps) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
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

## Decoder Streaming Overlap (`bench/stream_pipeline.py`)

Measured on an idle Slurm L40S (16 frames/call, median of 7 reps, 2 contexts +
1 upload stream, 0 new device allocations after warmup):

| Dataset | Upload (ms) | Device Decode (ms) | Pipelined (ms) | `pipe / max(up, dev)` |
|---|---:|---:|---:|---:|
| `silicon_lz4` | 0.091 | 0.741 (~193 GB/s) | 0.513 | 0.692 |
| `silicon_zstd` | 0.032 | 2.615 (~55 GB/s) | 1.673 | 0.640 |
| `ceo2_lz4` | 2.350 | 1.711 (~167 GB/s) | 2.489 | 1.059 |
| `ceo2_zstd` | 2.187 | 5.046 (~57 GB/s) | 5.460 | 1.082 |
