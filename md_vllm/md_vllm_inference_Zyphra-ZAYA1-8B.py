import json
from typing import Any


import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git")
    # .run_commands("pip install vllm@git+https://github.com/Zyphra/vllm.git@zaya1-pr".split())
    # .run_commands("pip install transformers@git+https://github.com/Zyphra/transformers.git@zaya1".split())
    .pip_install(
        # "vllm",
        "vllm@git+https://github.com/Zyphra/vllm.git@zaya1-pr",
        # "transformers@git+https://github.com/Zyphra/transformers.git@zaya1",
        # "transformers==5.0.0",
        # "vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly",
        "huggingface_hub",
        "flashinfer-python",
        # "hf_transfer",
        # "torch==2.9.1",
        # "addict",
        # "matplotlib",
        extra_options="-vvv",
    )
    # .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
)

MODEL_NAME = "Zyphra/ZAYA1-8B"
MODEL_REVISION = "main"


# hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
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
    timeout=60 * MINUTES,  # how long should we wait for container start?
    volumes={
        # "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(  # how many requests can one replica handle? tune carefully!
    max_inputs=32
)
@modal.web_server(port=VLLM_PORT, startup_timeout=60 * MINUTES)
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
        "bfloat16",
        # "--mamba-cache-dtype",
        # "float32",
        # "--reasoning-parser",
        # "qwen3",
        # "--enable-auto-tool-choice",
        # "--tool-call-parser",
        # "zaya_xml",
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

