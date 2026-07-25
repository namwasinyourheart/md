import time
from io import BytesIO
from pathlib import Path

import modal
from fastapi import FastAPI, Form, Response
from pydantic import BaseModel

web_app = FastAPI()

app = modal.App("flux2-dev")

flux_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git", "libglib2.0-0", "libsm6", "libxrender1", "libxext6", "ffmpeg", "libgl1")
    .pip_install(
        "diffusers",
        "transformers",
        "accelerate",
        "torch",
        "sentencepiece",
        "huggingface_hub[hf_transfer]",
        "safetensors",
        "fastapi",
        "uvicorn",
        "python-multipart",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

MINUTES = 60
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 4.0

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)


@app.cls(
    image=flux_image,
    gpu="A100",
    scaledown_window=20 * MINUTES,
    timeout=30 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
    secrets=[modal.Secret.from_name("general")],
)
class Model:
    @modal.enter()
    def enter(self):
        import torch
        from diffusers import Flux2Pipeline

        self.pipe = Flux2Pipeline.from_pretrained(
            "black-forest-labs/FLUX.2-dev",
            torch_dtype=torch.bfloat16,
            device_map="balanced",
        )

    @modal.method()
    def inference(self, prompt: str) -> bytes:
        print(f"generating image for prompt: {prompt}")
        out = self.pipe(
            prompt,
            output_type="pil",
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
        ).images[0]

        byte_stream = BytesIO()
        out.save(byte_stream, format="JPEG")
        return byte_stream.getvalue()


@web_app.post("/generate")
async def generate(prompt: str = Form(...)):
    print(f"received prompt: {prompt}")
    image_bytes = await Model().inference.remote.aio(prompt)
    print("image generated successfully")
    return Response(content=image_bytes, media_type="image/jpeg")


@app.function(
    image=flux_image,
    scaledown_window=20 * MINUTES,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def api():
    return web_app


@app.local_entrypoint()
def main(prompt: str = "A serene landscape with mountains and a lake at sunset, digital art style"):
    t0 = time.time()
    image_bytes = Model().inference.remote(prompt)
    print(f"inference latency: {time.time() - t0:.2f}s")

    output_path = Path("/tmp") / "flux2" / "output.jpg"
    output_path.parent.mkdir(exist_ok=True, parents=True)
    output_path.write_bytes(image_bytes)
    print(f"output saved to {output_path}")
