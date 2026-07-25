from io import BytesIO
from typing import Optional

import bentoml
import torch
from diffusers import Flux2Pipeline, AutoModel
from huggingface_hub import login
from pydantic import BaseModel
from transformers import Mistral3ForConditionalGeneration

import os

REPO_ID = "diffusers/FLUX.2-dev-bnb-4bit"


class GenerationInput(BaseModel):
    prompt: str
    num_inference_steps: int = 50
    guidance_scale: float = 4.0
    seed: Optional[int] = None


@bentoml.service
class Flux2Service:
    def __init__(self):
        login(token=os.environ["HUGGINGFACEHUB_API_TOKEN"], add_to_git_credential=False)

        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
            REPO_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cpu"
        )
        dit = AutoModel.from_pretrained(
            REPO_ID, subfolder="transformer", torch_dtype=torch.bfloat16, device_map="cpu"
        )
        self.pipe = Flux2Pipeline.from_pretrained(
            REPO_ID, text_encoder=text_encoder, transformer=dit, torch_dtype=torch.bfloat16
        )
        self.pipe.enable_model_cpu_offload()

    @bentoml.api(route=f"/run/{REPO_ID}")
    async def generate(self, input: GenerationInput) -> bytes:
        kwargs = dict(
            prompt=input.prompt,
            num_inference_steps=input.num_inference_steps,
            guidance_scale=input.guidance_scale,
        )

        if input.seed is not None:
            kwargs["generator"] = torch.Generator("cuda").manual_seed(input.seed)

        image = self.pipe(**kwargs).images[0]

        byte_stream = BytesIO()
        image.save(byte_stream, format="JPEG")
        return byte_stream.getvalue()
