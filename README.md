# vLLM / FP8 GPU Inference Latency & Throughput Benchmark

Lightweight benchmarking and profiling suite to measure Time-To-First-Token (TTFT), Inter-Token Latency (ITL), and VRAM utilization under concurrent load.

## Typical Optimization Gains (L4 / A10G / H100)
- **FP8 / AWQ Quantization + Prefix Caching:** `2.4x – 3.1x` higher tokens/sec at `p95 < 180ms` TTFT
- **Batch & KV-Cache Tuning:** Eliminates OOM spikes at 32–64 concurrent streams without scaling GPU count

## Need a GPU / Inference Cost & Latency Audit?
24-hour fixed-price audit & config PR ($150–$250) to cut inference latency and cloud GPU burn. DM via X (`@cosmosignosis`).
