"""Service network and driver environment conventions injected for Modal sandboxes.

Each Modal sandbox runs in an isolated network namespace using IPv4 loopback and fixed local ports.
"""

SERVICE_HOST_ENV = "HARBOR_SERVICE_HOST"


def modal_driver_env(engine: str) -> dict[str, str]:
    """Modal gVisor provides host CUDA compatibility directly; disable vLLM compat library overrides."""
    return {"HARBOR_CUDA_COMPATIBILITY": "0"} if engine == "vllm" else {}


def configure_job_network(config: dict, environment: str | None = None) -> bool:
    """Populate network environment variables for the resolved Harbor environment provider."""
    selected = config.get("environment", {})
    backend = environment or selected.get("import_path") or selected.get("type")
    if backend not in {"modal", "harbor.environments.modal:ModalEnvironment",
                       "harbor_envs.modal:ModalEnvironment"}:
        return False
    env = config.setdefault("environment", {}).setdefault("env", {})
    env.update(modal_network_env())
    return True


def modal_network_env(service_port: int = 8000) -> dict[str, str]:
    """Return the single-service Modal network environment shared across execution phases."""
    if type(service_port) is not int or not 1024 <= service_port <= 65535:
        raise ValueError("service_port must be an integer between 1024 and 65535")
    if service_port in {29500, 29501}:
        raise ValueError("service_port overlaps distributed communication ports")
    return {
        SERVICE_HOST_ENV: "0.0.0.0",
        "HARBOR_SERVICE_PORT": str(service_port),
        "HARBOR_DIST_PORT": "29500",
        "HARBOR_DP_RPC_PORT": "29501",
        "VLLM_PORT": "29500",
        "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE": "tcp://127.0.0.1:29500",
    }
