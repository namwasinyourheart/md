import modal

MODEL_NAME = "microsoft/VibeVoice-ASR"

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.10")
    .entrypoint([])
    .apt_install("git", "ffmpeg", "libsndfile1")
    .run_commands("git clone https://github.com/microsoft/VibeVoice.git /app")
    .pip_install("vllm==0.14.1")
    .run_commands("pip install -e '/app[vllm]'")
    .pip_install("hf_transfer", "huggingface_hub")
    .env(
        {
            "VIBEVOICE_FFMPEG_MAX_CONCURRENCY": "64",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
        }
    )
)

app_name = MODEL_NAME.replace("/", "__").replace("-", "_").replace(".", "_")
app = modal.App(app_name)

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000


@app.function(
    image=vllm_image,
    gpu=f"A100:{N_GPU}",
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

    subprocess.Popen(
        [
            "python3",
            "/app/vllm_plugin/scripts/start_server.py",
            "--skip-deps",
            "--model",
            MODEL_NAME,
            "--port",
            str(VLLM_PORT),
        ]
    )
