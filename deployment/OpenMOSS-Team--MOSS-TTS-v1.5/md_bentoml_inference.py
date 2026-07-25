import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install(
        "bentoml",
        "huggingface_hub[hf_transfer]",
        "transformers",
        "accelerate",
        "torch",
        "torchaudio",
        "soundfile",
        "numpy",
        "python-dotenv",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(
        "/home/nampv1/projects/md/deployment/OpenMOSS-Team--MOSS-TTS-v1.5/bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "OpenMOSS-Team/MOSS-TTS-v1.5"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
BENTOML_PORT = 3000


@app.function(
    image=vllm_image,
    gpu=f"L40S:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
    },
    secrets=[
        modal.Secret.from_name("general"),
    ],
)
@modal.concurrent(max_inputs=8)
@modal.web_server(port=BENTOML_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:MossTTSService",
        "--reload",
    ]

    print("Launching:", " ".join(cmd))
    subprocess.Popen(cmd)
