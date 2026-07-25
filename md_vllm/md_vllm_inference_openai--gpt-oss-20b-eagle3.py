import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    # .cmd(
    #     "pip install vllm@git+https://github.com/vllm-project/vllm.git@refs/pull/40898/head".split()
    # )
    .cmd("pip install git+https://github.com/huggingface/transformers.git".split())
    .pip_install(
        "vllm",
        # "torch",
        "huggingface_hub",
        "flashinfer-python",
        "hf_transfer",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            # "VLLM_USE_STANDALONE_COMPILE": "0",
            # "VLLM_FLASH_ATTN_VERSION": "3",
        }  # faster model transfers
    )
)


MODEL_NAME = "openai/gpt-oss-20b"
MODEL_REVISION = "main"


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

FAST_BOOT = True

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app_name = f"{app_name}_eagle3"

app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000


@app.function(
    image=vllm_image,
    gpu=f"L40S:{N_GPU}",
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
        # "--disable-torch-compile",
    ]

    # cmd += [
    #     '--speculative-config',
    #     '{"method": "dflash", "model": "z-lab/gpt-oss-20b-DFlash", "num_speculative_tokens": 15}',
    #     # '--attention-backend',
    #     # 'flash_attn',
    #     '--max-num-batched-tokens',
    #     '32768',
    # ]

    # FAST_BOOT = False

    # # enforce-eager disables both Torch compilation and CUDA graph capture
    # # default is no-enforce-eager. see the --compilation-config flag for tighter control
    # cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    # # cmd += ["--kv-transfer-config '{'kv_connector':'LMCacheConnectorV1','kv_role':'kv_both'}'"]

    N_GPU = 1
    # assume multiple GPUs are for splitting up large matrix multiplications
    cmd += ["--tensor-parallel-size", str(N_GPU)]

    cmd += [
        "--speculative-config",
        '{"model": "RedHatAI/gpt-oss-20b-speculator.eagle3", "num_speculative_tokens": 3, "method": "eagle3"}',
    ]

    print(cmd)

    subprocess.Popen(cmd)

