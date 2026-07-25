import subprocess
import time
import urllib.request
from pathlib import Path

import modal

# Path specification for HF and Triton caches
VOL_MNT: Path = Path("/mnt/models-vol")
# HF_HOME: Path = VOL_MNT / "cache"
HF_HOME = Path("/mnt/models-vol/cache_huggingface")
# MODEL_REPO_PATH: Path = Path("/root/models")
MODEL_REPO_PATH = Path("/mnt/models-vol/model_repository/")

# Use a Volume to cache HuggingFace models so we don't download them on
# every container start.
model_volume = modal.Volume.from_name("models-vol", create_if_missing=True)


# # Build a Triton image with our model configuration.
# triton_image = (
#     modal.Image.from_registry(
#         "nvcr.io/nvidia/tritonserver:25.06-py3",
#         add_python="3.11",
#     )
#     # .run_commands(
#     #     "apt-get update && apt-get install -y python3 python3-pip",
#     #     "ln -sf /usr/bin/python3 /usr/bin/python",
#     # )
#     .pip_install("torch==2.9.1", "transformers==4.57.3")
#     .entrypoint([])
#     .run_commands("ln -sf /usr/bin/python3 /usr/bin/python")
#     # .run_commands(
#     #     "apt-get update && apt-get install -y python3-pip",
#     #     "pip3 install torch==2.9.1 transformers==4.57.3",
#     #     # 👇 THIS is the important part
#     #     "/opt/tritonserver/backends/python/install_python_packages.sh torch==2.9.1 transformers==4.57.3",
#     # )
#     # .pip_install("torch==2.9.1", "transformers==4.57.3")
#     .env({"HF_HOME": HF_HOME.as_posix(), "HF_XET_HIGH_PERFORMANCE": "1"})
#     # .add_local_dir("./models", MODEL_REPO_PATH.as_posix())
# )



# image = (
#     modal.Image.from_registry(
#         "nvcr.io/nvidia/tritonserver:25.06-py3",
#         add_python="3.11",
#     )
#     .dockerfile_commands(
#         "ENV HF_HOME=/mnt/models-vol/cache_huggingface",
#         "ENV HF_XET_HIGH_PERFORMANCE=1",
#     )
#     .dockerfile_commands(
#         "RUN pip install torch==2.9.1 transformers==4.57.3",
#     )

# )

image = modal.Image.from_dockerfile("Dockerfile")


app = modal.App(
    "google--translategemma-4b-it",
    image=image,
    volumes={
        VOL_MNT.as_posix(): model_volume,
        "/root/.triton": modal.Volume.from_name("triton-cache", create_if_missing=True),
    },
)


@app.cls(
    gpu="a10g",
    timeout=30 * 60,
)
@modal.concurrent(
    # Concurrent requests a single Triton server can handle.
    # Modal will scale containers using this.
    max_inputs=1_000,
)
class TritonServer:
    @modal.enter()
    def _start_triton(self):
        # 1) Start Triton server as a background process
        # Default ports: HTTP=8000, gRPC=8001, metrics=8002.
        self.triton_proc = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={MODEL_REPO_PATH}",
                "--exit-on-error=true",
            ]
        )

        # 2) Wait for Triton server to be ready
        self._wait_for_server_ready()

    @staticmethod
    def _wait_for_server_ready():
        url = "http://localhost:8000/v2/health/ready"
        start = time.time()
        while True:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        print("Triton HTTP ready for inference!")
                        return
            except Exception:
                pass

            # Exit after 5 minutes
            if (time.time() - start) > 60 * 5:
                raise RuntimeError("Triton startup timed out")

    # Expose the server running on port 8000 as Modal web endpoint.
    @modal.web_server(
        port=8000,
        label="google--translategemma-4b-it",
    )
    def serve(self):
        pass

    @modal.exit()
    def shutdown_triton_server(self):
        print("Shutting down Triton server...")
        self.triton_proc.terminate()