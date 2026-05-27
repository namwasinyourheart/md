import modal

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.10",
    )
    .apt_install(
        "espeak-ng",
        "clang",
        "build-essential",
        "cmake",
    )
    .pip_install(
        "bentoml",
        "vieneu",
        "torch",
        "numpy",
        "soundfile",
    )
    .add_local_file(
        "bentoml_service.py",
        "/bentoml_deploy/bentoml_service.py",
        copy=True,
    )
    .workdir("/bentoml_deploy")
)

MODEL_NAME = "vieneu-tts"
N_GPU = 1

app = modal.App(MODEL_NAME.replace("-", "_"))

MINUTES = 60
BENTOML_PORT = 3000


@app.function(
    image=vllm_image,
    gpu=f"A10G:{N_GPU}",
    scaledown_window=15 * MINUTES,
    timeout=10 * MINUTES,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=BENTOML_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "bentoml",
        "serve",
        "bentoml_service:VieneuTTSService",
        "--reload",
        "--port",
        str(BENTOML_PORT),
    ]

    print("Launching:", " ".join(cmd))
    subprocess.Popen(" ".join(cmd), shell=True)
