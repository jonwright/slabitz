"""Benchmark harness for slabitz: the L40S regression gate and pipeline timing.

Submodules:
  gate            the L40S regression gate (bench/gate.py): the one performance claim
  pac_matrix      pac-zstd encoder parity/ratio matrix
  stream_pipeline device-resident encode+decode throughput pipeline
  docs_matrix     device-resident encode+decode over the documented datasets
  old_cards       correctness-only checks on old NVIDIA cards
"""
