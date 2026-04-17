import json
from typing import Any

import aiohttp
import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .cmd("pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly".split())
    .cmd("pip install git+https://github.com/huggingface/transformers.git".split())
    .pip_install(
        "vllm",
        # "transformers==5.0.0",
        # "vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly",
        "huggingface_hub",
        "flashinfer-python",
        "hf_transfer",
        # "torch==2.9.1",
        # "addict",
        # "matplotlib",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
)

import argparse
import sys

# parser = argparse.ArgumentParser()
# parser.add_argument(
#     "--model-name",
#     default="Qwen/Qwen2.5-3B-Instruct",
#     help="HuggingFace model repo name",

# )
# parser.add_argument(
#     "--model-revision",
#     default="main",
#     help="Model revision / commit hash",
# )

# Modal injects its own args; ignore unknown ones
# args, _ = parser.parse_known_args(sys.argv[1:])

# MODEL_NAME = "Qwen/Qwen3-8B-FP8"
# MODEL_REVISION = "220b46e3b2180893580a4454f21f22d3ebb187d3"  # avoid nasty surprises when repos update!

# MODEL_NAME = args.model_name #"nanonets/Nanonets-OCR-s"
# MODEL_REVISION = args.model_revision #"main"


# MODEL_NAME = "zai-org/GLM-OCR" #'PaddlePaddle/PaddleOCR-VL-1.5' #"nanonets/Nanonets-OCR-s"
# MODEL_NAME = "nanonets/Nanonets-OCR-s"
MODEL_NAME = "lightonai/LightOnOCR-2-1B"
MODEL_REVISION = "main"


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

FAST_BOOT = True

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000


@app.function(
    image=vllm_image,
    gpu=f"A100:{N_GPU}",
    scaledown_window=60 * MINUTES,  # how long should we stay up with no requests?
    timeout=10 * MINUTES,  # how long should we wait for container start?
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(  # how many requests can one replica handle? tune carefully!
    max_inputs=32
)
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
        "llm",
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--dtype",
        "auto",
        # "--enable-multimodal",
        "--trust-remote-code",
        # "--allowed-local-media-path"
        "--no-enable-prefix-caching",
        "--uvicorn-log-level=info",
    ]
    # FAST_BOOT = False

    # enforce-eager disables both Torch compilation and CUDA graph capture
    # default is no-enforce-eager. see the --compilation-config flag for tighter control
    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    # cmd += ["--kv-transfer-config '{'kv_connector':'LMCacheConnectorV1','kv_role':'kv_both'}'"]

    N_GPU = 1
    # assume multiple GPUs are for splitting up large matrix multiplications
    cmd += ["--tensor-parallel-size", str(N_GPU)]

    print(cmd)

    subprocess.Popen(" ".join(cmd), shell=True)

