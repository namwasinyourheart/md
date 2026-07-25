import modal

_nemo_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .apt_install("libsndfile1", "ffmpeg", "git")
    .pip_install("Cython", "packaging")
    .pip_install(
        "nv-one-logger-core",
        "nv-one-logger-training-telemetry",
        "nv-one-logger-pytorch-lightning-integration",
    )
    .pip_install(
        "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main",
        # timeout=1800,
    )
    .pip_install(
        "nv-one-logger-training-telemetry",
        "nv_one_logger-core",
        "lightning",
        "hydra-core",
        "bentoml",
        "huggingface_hub[hf_transfer]",
        "torch",
        "pydantic",
        "python-dotenv",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "nvidia/nemotron-3.5-asr-streaming-0.6b"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60
BENTOML_PORT = 3000


@app.function(
    image=_nemo_image,
    gpu=f"A10G:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=30 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[
        modal.Secret.from_name("general"),
    ],
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=BENTOML_PORT, startup_timeout=30 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:NemotronASRService",
        "--reload",
    ]

    print("Launching:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)
