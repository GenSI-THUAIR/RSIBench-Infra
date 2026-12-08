"""Continuously consume TensorRT-LLM iteration stats so fixed-window idle metrics track active requests.

Arguments: forwarded verbatim to trtllm-serve.
Example: python3 -P trtllm_window_metrics.py serve MODEL --extra_llm_api_options CONFIG
"""
import asyncio
import inspect


def iteration_end_load(stats):
    active, completed, queued = (stats[key] for key in ("numActiveRequests", "numCompletedRequests", "numQueuedRequests"))
    if any(type(value) is not int or value < 0 for value in (active, completed, queued)) or completed > active:
        raise ValueError("invalid TRT-LLM iteration request counts")
    return {**stats, "numActiveRequests": active - completed}


async def collect_iteration_stats(server):
    if server.metrics_collector is None or server._iteration_stats_buffer is None:
        raise RuntimeError("fixed-window metrics require return_perf_metrics and enable_iter_perf_stats")
    while True:
        async for stats in server.generator.get_stats_async(timeout=0.5):
            server.metrics_collector.log_iteration_stats(iteration_end_load(stats))
            server._iteration_stats_buffer.append(stats)
        await asyncio.sleep(0.05)


def main():
    from tensorrt_llm.commands.serve import main as serve_main
    from tensorrt_llm.serve.openai_server import OpenAIServer
    if not inspect.iscoroutinefunction(OpenAIServer._iteration_stats_collector_loop):
        raise RuntimeError("TRT-LLM iteration collector API changed")
    OpenAIServer._iteration_stats_collector_loop = collect_iteration_stats
    serve_main()


if __name__ == "__main__":
    main()
