import modal

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.10",
    )
    .pip_install(
        "voxcpm",
        "bentoml",
        # "huggingface_hub[hf_transfer]",
        "huggingface-hub",
        "hf_transfer",
        "numpy",
        "torch>=2.5.0",
        "soundfile",
        "pydantic",
        "python-dotenv",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VOXCPM_LOAD_DENOISER": "false",
    })
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "openbmb/VoxCPM2"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60
BENTOML_PORT = 3000


@app.function(
    image=vllm_image,
    gpu=f"A10G:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[
        modal.Secret.from_name("general")
    ],
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=BENTOML_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:VoxCPM2Service",
        "--reload",
    ]

    print("Launching:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)
