import json
from typing import Any

import aiohttp
import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .pip_install(
        "vllm>=0.19.0",
        "huggingface_hub[hf_transfer]==0.35.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

MODEL_NAME = "Qwen/Qwen3.5-2B"
MODEL_REVISION = "main"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

FAST_BOOT = False

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app_name +="-var1"
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000


@app.function(
    image=vllm_image,
    gpu=f"H200:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=30 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--revision",
        MODEL_REVISION,
        "--served-model-name",
        MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--dtype",
        "auto",
        "--trust-remote-code",
        # "--reasoning-parser",
        # "qwen3",
        # "--enable-auto-tool-choice",
        # "--tool-call-parser",
        # "qwen3_coder",
        "--max-model-len",
        "262144",
        "--gpu-memory-utilization",
        "0.9",
        # "--kv-cache-dtype",
        # "fp8",
        "--uvicorn-log-level",
        "info",
    ]

    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    cmd += ["--tensor-parallel-size", str(N_GPU)]
    cmd += ["--quantization", "fp8"]

    print(cmd)

    subprocess.Popen(" ".join(cmd), shell=True)
