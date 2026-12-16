# Repro: the wave-divergence deadlock

`run_wave_loop_divergence.py` demonstrates the wave-divergence rule of
`AGENTS.md`: a loop containing wave ops whose trip count differs by lane
deadlocks the CUDA warp. It hangs on purpose (the original form), so no suite
runs it. Run it only under a timeout:

    timeout 60 python3 tests/repro/run_wave_loop_divergence.py
