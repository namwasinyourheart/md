import os
from pathlib import Path
from typing import Optional

import bentoml
import torch
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "google/translategemma-4b-it"


class TranslateTextRequest(BaseModel):
    text: str
    source_lang_code: str
    target_lang_code: str


class TranslateImageRequest(BaseModel):
    image_url: str
    source_lang_code: str
    target_lang_code: str


class TranslateResponse(BaseModel):
    translated_text: str


def setup_environment() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass

    try:
        from huggingface_hub import login  # type: ignore

        token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
        if token:
            login(token=token)
    except Exception:
        pass


@bentoml.service
class TranslateGemmaService:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        # Use bfloat16 on GPU for better perf, fallback to float32 on CPU
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, device_map="auto").to(dtype)

    @bentoml.api(route=f"/run/{MODEL_ID}/translate-text")
    async def translate_text(self, request: TranslateTextRequest) -> TranslateResponse:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": request.source_lang_code,
                        "target_lang_code": request.target_lang_code,
                        "text": request.text,
                    }
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Move tensors to device, but preserve integer dtypes for input_ids and attention_mask
        inputs = {
            k: (
                v.to(self.model.device, dtype=self.model.dtype)
                if isinstance(v, torch.Tensor) and v.dtype in [torch.float32, torch.float16, torch.bfloat16]
                else v.to(self.model.device) if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in inputs.items()
        }
        input_len = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            generation = self.model.generate(**inputs, do_sample=False, max_new_tokens=1024)

        generation = generation[0][input_len:]
        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return TranslateResponse(translated_text=decoded)

    @bentoml.api(route=f"/run/{MODEL_ID}/translate-image")
    async def translate_image(self, request: TranslateImageRequest) -> TranslateResponse:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source_lang_code": request.source_lang_code,
                        "target_lang_code": request.target_lang_code,
                        "url": request.image_url,
                    }
                ],
            }
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # Move tensors to device, but preserve integer dtypes for input_ids and attention_mask
        inputs = {
            k: (
                v.to(self.model.device, dtype=self.model.dtype)
                if isinstance(v, torch.Tensor) and v.dtype in [torch.float32, torch.float16, torch.bfloat16]
                else v.to(self.model.device) if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in inputs.items()
        }
        input_len = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            generation = self.model.generate(**inputs, do_sample=False, max_new_tokens=1024)

        generation = generation[0][input_len:]
        decoded = self.processor.decode(generation, skip_special_tokens=True)
        return TranslateResponse(translated_text=decoded)
