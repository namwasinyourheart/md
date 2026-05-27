import modal


bento_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .apt_install("git")
    .pip_install(
        "bentoml",
        "torch",
        "torchaudio",
        "numpy",
        "soundfile",
        "pydantic",
        "python-dotenv",
        "huggingface_hub[hf_transfer]",
        "safetensors",
        "einops",
        "dac",
        "git+https://github.com/TuananhCR/Dia-Finetuning-Vietnamese.git",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "cosrigel/dia-finetuning-vnese"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
dia_model_vol = modal.Volume.from_name("dia-models", create_if_missing=True)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60
BENTOML_PORT = 3000


@app.function(
    image=bento_image,
    gpu=f"A10G:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/models": dia_model_vol,
    },
    env={
        "DIA_MODEL_DIR": "/root/models/tts/cosrigel--dia-finetuning-vnese",
    },
    secrets=[
        modal.Secret.from_name("general"),
    ],
)
@modal.concurrent(max_inputs=4)
@modal.web_server(port=BENTOML_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:DiaVietnameseTTSService",
        "--reload",
    ]

    print("Launching:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)
