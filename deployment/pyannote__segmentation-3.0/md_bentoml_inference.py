import modal

bentoml_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu24.04", add_python="3.10")
    .entrypoint([])
    .run_commands("apt update && apt install ffmpeg -y")
    .run_commands("ffmpeg -version")
    .run_commands("pip install --upgrade torch==2.8.0+cu129 torchaudio==2.8.0+cu129 --index-url https://download.pytorch.org/whl/cu129")
    .pip_install(
        "transformers==4.57.1",
        "bentoml==1.4.35",
        "huggingface_hub[hf_transfer]==0.35.0",
        "flashinfer-python==0.6.1",
        "torchcodec==0.6.0",
        "pydantic",
        "pyannote.audio",
        "fastapi"
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
    .env({"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "true"})
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True
    )
    .workdir("/bentoml_deploy")
)

MODEL_ID = "pyannote/speaker-diarization-3.1"
MODEL_REVISION = "main"


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

app_name = MODEL_ID.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
BENTOML_PORT = 3000

@app.function(
    image=bentoml_image,
    gpu=f"A100:{N_GPU}",
    scaledown_window=15 * MINUTES,  # how long should we stay up with no requests?
    timeout=10 * MINUTES,  # how long should we wait for container start?
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        # "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[modal.Secret.from_name("general")],
)
@modal.concurrent(  # how many requests can one replica handle? tune carefully!
    max_inputs=32
)
@modal.web_server(port=BENTOML_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:DiarizationService",
        "--reload",
        # "--port",
        # str(BENTOML_PORT),
    ]

    print(cmd)

    subprocess.Popen(" ".join(cmd), shell=True)

