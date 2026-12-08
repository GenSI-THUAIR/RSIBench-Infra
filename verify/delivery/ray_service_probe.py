"""Query all named Ray rank actors for status diagnostics without launching models or creating actors.

Args: expected rank count. Example: python ray_service_probe.py 4
Emits a single HARBOR_RAY_STATUS JSON line on stdout for host-side parsing.
"""
import json
import sys


def probe(count):
    import ray
    from serve_controller import ACTOR_PREFIX, NAMESPACE, ray_address
    ray.init(address=ray_address(), namespace=NAMESPACE, logging_level="ERROR")
    try:
        actors = [ray.get_actor(f"{ACTOR_PREFIX}{rank}", namespace=NAMESPACE) for rank in range(count)]
        return ray.get([actor.diagnostics.remote() for actor in actors], timeout=15)
    finally:
        ray.shutdown()


if __name__ == '__main__':
    count = int(sys.argv[1])
    if count < 1:
        raise ValueError('expected positive rank count')
    print('HARBOR_RAY_STATUS=' + json.dumps(probe(count)))
