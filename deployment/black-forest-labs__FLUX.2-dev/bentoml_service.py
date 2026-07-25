import base64
import os
from io import BytesIO
from typing import Optional

import bentoml
import torch
import transformers.models.pixtral.processing_pixtral
from diffusers import Flux2Pipeline
from huggingface_hub import login
from pydantic import BaseModel
from PIL import Image

# MODEL_ID = "black-forest-labs/FLUX.2-dev"
MODEL_ID = "diffusers/FLUX.2-dev-bnb-4bit" 


class PromptUpsampling(BaseModel):
    enabled: bool = False


class SeedConfig(BaseModel):
    seed: int = 0
    randomize_seed: bool = True


class Dimensions(BaseModel):
    width: int = 1024
    height: int = 1024


class InferenceParameters(BaseModel):
    num_inference_steps: int = 30
    guidance_scale: float = 4.0


class AdvancedSettings(BaseModel):
    prompt_upsampling: PromptUpsampling = PromptUpsampling()
    seed_configuration: SeedConfig = SeedConfig()
    dimensions: Dimensions = Dimensions()
    inference_parameters: InferenceParameters = InferenceParameters()
    match_input_size: bool = False


class GenerationInput(BaseModel):
    prompt: str
    image_base64: Optional[str] = None
    advanced_settings: AdvancedSettings = AdvancedSettings()


@bentoml.service
class Flux2Service:
    def __init__(self):
        login(token=os.environ["HUGGINGFACEHUB_API_TOKEN"], add_to_git_credential=False)

        from diffusers import Flux2Transformer2DModel, AutoencoderKLFlux2
        from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
        from transformers import Mistral3ForConditionalGeneration, AutoProcessor

        transformer = Flux2Transformer2DModel.from_pretrained(
            MODEL_ID, subfolder="transformer", torch_dtype=torch.bfloat16
        )
        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
            MODEL_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16
        )
        vae = AutoencoderKLFlux2.from_pretrained(
            MODEL_ID, subfolder="vae", torch_dtype=torch.bfloat16
        )
        tokenizer = AutoProcessor.from_pretrained(MODEL_ID, subfolder="tokenizer")
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            MODEL_ID, subfolder="scheduler"
        )

        self.pipe = Flux2Pipeline(
            transformer=transformer,
            text_encoder=text_encoder,
            vae=vae,
            tokenizer=tokenizer,
            scheduler=scheduler,
        )
        self.pipe.to("cuda")
        self.pipe.enable_model_cpu_offload()

    @bentoml.api(route=f"/run/{MODEL_ID}")
    async def generate(self, input: GenerationInput) -> bytes:
        adv = input.advanced_settings

        kwargs = dict(
            prompt=input.prompt,
            output_type="pil",
            num_inference_steps=adv.inference_parameters.num_inference_steps,
            guidance_scale=adv.inference_parameters.guidance_scale,
            height=adv.dimensions.height,
            width=adv.dimensions.width,
        )

        if adv.prompt_upsampling.enabled:
            kwargs["caption_upsample_temperature"] = 0.15

        if not adv.seed_configuration.randomize_seed:
            import torch

            kwargs["generator"] = torch.Generator("cuda").manual_seed(adv.seed_configuration.seed)

        if input.image_base64:
            image_data = base64.b64decode(input.image_base64)
            image = Image.open(BytesIO(image_data)).convert("RGB")
            if adv.match_input_size:
                kwargs["height"] = image.height
                kwargs["width"] = image.width
            kwargs["image"] = image

        out = self.pipe(**kwargs).images[0]

        byte_stream = BytesIO()
        out.save(byte_stream, format="JPEG")
        return byte_stream.getvalue()
