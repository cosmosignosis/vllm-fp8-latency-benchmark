import asyncio
import time
import numpy as np
import httpx


async def probe_stream(
    client: httpx.AsyncClient, url: str, model: str, prompt: str
) -> tuple[float, int]:
    t0 = time.perf_counter()
    ttft = None
    tokens = 0
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 128,
        "stream": True,
    }
    async with client.stream("POST", url, json=payload, timeout=60.0) as resp:
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                if ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                tokens += 1
    total_s = max(time.perf_counter() - t0, 1e-6)
    return (ttft or total_s * 1000.0), tokens


async def run_benchmark(
    url: str = "http://localhost:8000/v1/chat/completions",
    model: str = "meta-llama/Llama-3.1-8B-Instruct",
    concurrency: int = 16,
):
    async with httpx.AsyncClient() as client:
        tasks = [
            probe_stream(
                client,
                url,
                model,
                "Summarize KV-cache paging in three bullets.",
            )
            for _ in range(concurrency)
        ]
        results = await asyncio.gather(*tasks)

    ttfts = [r[0] for r in results]
    print(
        f"Concurrency: {concurrency} | p50 TTFT: {np.percentile(ttfts, 50):.1f}ms | p95 TTFT: {np.percentile(ttfts, 95):.1f}ms"
    )


if __name__ == "__main__":
    asyncio.run(run_benchmark())
