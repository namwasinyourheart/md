import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    # .cmd("pip install -U vllm --extra-index-url https://wheels.vllm.ai/nightly".split())
    .cmd("pip install git+https://github.com/huggingface/transformers.git".split())
    .run_commands(
        "apt-get update && apt-get install -y git",
        "git clone --depth 1 https://github.com/vllm-project/vllm-omni.git /opt/vllm-omni",
        "pip install -e /opt/vllm-omni",
    )
    .pip_install(
        "vllm==0.19.0",
        "voxcpm",
        "huggingface_hub",
        "flashinfer-python",
        "hf_transfer",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
)

MODEL_NAME = "openbmb/VoxCPM2"
MODEL_REVISION = "main"


def _prepare_voxcpm_hf_config(model_path: str, config_path: str) -> None:
    import json
    import os
    import shutil

    os.makedirs(config_path, exist_ok=True)

    shutil.copyfile(
        os.path.join(model_path, "config.json"),
        os.path.join(config_path, "config.json"),
    )

    generation_src = os.path.join(model_path, "generation_config.json")
    generation_dst = os.path.join(config_path, "generation_config.json")
    if os.path.exists(generation_src):
        shutil.copyfile(generation_src, generation_dst)

    cfg_path = os.path.join(config_path, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["model_type"] = "voxcpm"
    cfg.setdefault("architectures", ["VoxCPMForConditionalGeneration"])

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def _patch_voxcpm_model_config_inplace(model_path: str) -> None:
    import json
    import os

    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["model_type"] = "voxcpm"
    cfg.setdefault("architectures", ["VoxCPMForConditionalGeneration"])

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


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
    timeout=60 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
    },
)
def download_model():
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        revision=MODEL_REVISION,
        cache_dir="/root/.cache/huggingface",
    )

    _patch_voxcpm_model_config_inplace(model_path=model_path)
    hf_cache_vol.commit()


@app.local_entrypoint()
def main(download: bool = True):
    if download:
        download_model.remote()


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

    from huggingface_hub import snapshot_download

    model_path = snapshot_download(
        repo_id=MODEL_NAME,
        revision=MODEL_REVISION,
        cache_dir="/root/.cache/huggingface",
        local_files_only=True,
    )
    _patch_voxcpm_model_config_inplace(model_path=model_path)

    vllm_args = [
        "serve",
        model_path,
        # "--revision",
        # MODEL_REVISION,
        # "--served-model-name",
        # MODEL_NAME,
        # "llm",
        # "--omni",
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
    # cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]
    # cmd += ["--kv-transfer-config '{'kv_connector':'LMCacheConnectorV1','kv_role':'kv_both'}'"]

    N_GPU = 1
    # assume multiple GPUs are for splitting up large matrix multiplications
    vllm_args += ["--tensor-parallel-size", str(N_GPU)]

    print(["vllm", *vllm_args])

    wrapper = (
        "import sys; "
        "import voxcpm; "
        "from vllm.entrypoints.cli.main import main; "
        "sys.argv = ['vllm'] + sys.argv[1:]; "
        "main()"
    )
    subprocess.Popen(["python3", "-c", wrapper, *vllm_args])

