from pathlib import Path

import modal

_bentoml_service = Path(__file__).parent / "bentoml_service1.py"

flux_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git", "libglib2.0-0", "libsm6", "libxrender1", "libxext6", "ffmpeg", "libgl1")
    .pip_install(
        "diffusers",
        "transformers",
        "bitsandbytes",
        "accelerate",
        "torch",
        "torchvision",
        "sentencepiece",
        "huggingface_hub[hf_transfer]",
        "safetensors",
        "bentoml",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file(
        str(_bentoml_service),
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "black-forest-labs/FLUX.2-dev"
MODEL_NAME = "diffusers/FLUX.2-dev-bnb-4bit" 
MINUTES = 60
BENTOML_PORT = 3000

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)


@app.function(
    image=flux_image,
    gpu="L40S",
    scaledown_window=20 * MINUTES,
    timeout=30 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("general")],
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=BENTOML_PORT, startup_timeout=30 * MINUTES)
def serve():
    import subprocess

    cmd = ["bentoml", "serve", "bentoml_service:Flux2Service"]
    print(cmd)
    subprocess.Popen(" ".join(cmd), shell=True)
