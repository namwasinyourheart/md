import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .pip_install(
        "vllm",
        "huggingface_hub[hf_transfer]",
        "flashinfer-python",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
)


MODEL_NAME = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "main"


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

FAST_BOOT = True

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000
MAX_MODEL_LENGTH=16384

@app.function(
    image=vllm_image,
    gpu=f"A100-80GB:{N_GPU}",
    scaledown_window=15 * MINUTES,  # how long should we stay up with no requests?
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
        # "--max-model-len",
        # str(MAX_MODEL_LENGTH),
        "--uvicorn-log-level=info",
    ]
    # FAST_BOOT = False

    # enforce-eager disables both Torch compilation and CUDA graph capture
    # default is no-enforce-eager. see the --compilation-config flag for tighter control
    # cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    # cmd += ["--kv-transfer-config '{'kv_connector':'LMCacheConnectorV1','kv_role':'kv_both'}'"]

    N_GPU = 1
    # assume multiple GPUs are for splitting up large matrix multiplications
    cmd += ["--tensor-parallel-size", str(N_GPU)]

    print(cmd)

    subprocess.Popen(" ".join(cmd), shell=True)

