import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .pip_install(
        "bentoml",
        "huggingface_hub[hf_transfer]",
        "transformers>=5.4.0",
        "accelerate",
        "torch",
        "sentencepiece",
        "protobuf",
        "pydantic",
        "fastapi",
        "soundfile",
        "librosa",
        "python-dotenv",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})  # faster model transfers
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "CohereLabs/cohere-transcribe-03-2026" 
MODEL_REVISION = "main"


hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
# vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

# FAST_BOOT = True

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000
BENTOML_PORT = 3000

@app.function(
    image=vllm_image,
    gpu=f"A10G:{N_GPU}",
    scaledown_window=15 * MINUTES,  # how long should we stay up with no requests?
    timeout=10 * MINUTES,  # how long should we wait for container start?
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        # "/root/.cache/vllm": vllm_cache_vol,
    },
    secrets=[
        modal.Secret.from_name("general")
    ],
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
        "bentoml_service:CohereTranscribeService",
        "--reload",
        # "--port",
        # str(BENTOML_PORT),
    ]

    print(cmd)

    subprocess.Popen(" ".join(cmd), shell=True)
