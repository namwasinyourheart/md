import io
import os
import importlib.util
from pathlib import Path
from typing import Optional, Annotated

import bentoml
import numpy as np
import torch
from pydantic import BaseModel
from bentoml.validators import ContentType
from transformers import AutoModel, AutoProcessor
import soundfile as sf


MODEL_ID = "OpenMOSS-Team/MOSS-TTS-v1.5"


class TTSRequest(BaseModel):
    text: str
    language: Optional[str] = None
    max_new_tokens: int = 4096


class CloneRequest(BaseModel):
    text: str
    language: Optional[str] = None
    max_new_tokens: int = 4096


def resolve_attn_implementation(device: str, dtype) -> str:
    if (
        device == "cuda"
        and importlib.util.find_spec("flash_attn") is not None
        and dtype in {torch.float16, torch.bfloat16}
    ):
        major, _ = torch.cuda.get_device_capability()
        if major >= 8:
            return "flash_attention_2"
    if device == "cuda":
        return "sdpa"
    return "eager"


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
class MossTTSService:
    def __init__(self):
        setup_environment()

        # Disable the broken cuDNN SDPA backend (per MOSS-TTS docs)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        attn_impl = resolve_attn_implementation(self.device, self.dtype)
        print(f"[INFO] device={self.device} dtype={self.dtype} attn_implementation={attn_impl}")

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
        )
        self.processor.audio_tokenizer = self.processor.audio_tokenizer.to(self.device)

        self.model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            attn_implementation=attn_impl,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

    def _generate(self, conversations, max_new_tokens: int = 4096) -> bytes:
        batch = self.processor(conversations, mode="generation")
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
            )

        messages = self.processor.decode(outputs)
        audio = messages[0].audio_codes_list[0]
        sr = self.processor.model_config.sampling_rate

        if isinstance(audio, torch.Tensor):
            audio_np = audio.detach().cpu().numpy()
        else:
            audio_np = np.asarray(audio)

        buf = io.BytesIO()
        sf.write(buf, audio_np, sr, format="WAV")
        buf.seek(0)
        return buf.getvalue()

    @bentoml.api(route=f"/run/{MODEL_ID}/tts")
    async def tts(
        self,
        text: str,
        language: Optional[str] = None,
        max_new_tokens: int = 4096,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        kwargs = {}
        if language:
            kwargs["language"] = language
        msg = self.processor.build_user_message(text=text, **kwargs)
        return self._generate([[msg]], max_new_tokens=max_new_tokens)

    @bentoml.api(route=f"/run/{MODEL_ID}/clone")
    async def clone(
        self,
        text: str,
        ref_audio: Path,
        language: Optional[str] = None,
        max_new_tokens: int = 4096,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        kwargs = {}
        if language:
            kwargs["language"] = language
        msg = self.processor.build_user_message(
            text=text,
            reference=[str(ref_audio)],
            **kwargs,
        )
        return self._generate([[msg]], max_new_tokens=max_new_tokens)




# curl -X POST \
#   -H "Content-Type: application/json" \
#   -d '{
#         "text": "Chào bạn, đây là demo MOSS-TTS.",
#         "language": "Vietnamese",
#         "max_new_tokens": 2048
#       }' \
#   https://<modal-app-host>/run/OpenMOSS-Team/MOSS-TTS-v1.5/tts \
#   -o output.wav


#   curl -X POST \
#   -F text="Xin chào, vui lòng nói giống giọng tham chiếu." \
#   -F language="Chinese" \
#   -F max_new_tokens=2048 \
#   -F ref_audio=@/path/to/reference.wav \
#   https://<modal-app-host>/run/OpenMOSS-Team/MOSS-TTS-v1.5/clone \
#   -o cloned.wav