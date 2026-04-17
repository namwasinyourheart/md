import io
import os
from pathlib import Path
from typing import Optional, Annotated

import bentoml
import numpy as np
import torch
import soundfile as sf
from pydantic import BaseModel
from bentoml.validators import ContentType

try:
    from qwen_tts import Qwen3TTSModel
except Exception as e:  # pragma: no cover
    raise RuntimeError("qwen-tts must be installed: pip install -U qwen-tts") from e


MODEL_ID = "g-group-ai-lab/gwen-tts-0.6B"


class CloneRequest(BaseModel):
    text: str
    language: Optional[str] = None  # e.g., "Vietnamese"
    ref_text: Optional[str] = None
    temperature: float = 0.3
    top_k: int = 20
    top_p: float = 0.9
    max_new_tokens: int = 4096
    repetition_penalty: float = 2.0
    subtalker_do_sample: bool = True
    subtalker_temperature: float = 0.1
    subtalker_top_k: int = 20
    subtalker_top_p: float = 1.0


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
class GwenTTSService:
    def __init__(self):
        setup_environment()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        # Prefer flash attention 2 if available; fallback to sdpa
        attn_impl = os.environ.get("QWEN_TTS_ATTN", "flash_attention_2")
        if attn_impl == "flash_attention_2":
            try:
                import flash_attn  # noqa: F401
            except Exception:
                attn_impl = "sdpa"
        else:
            attn_impl = "sdpa"

        self.model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map=device if device == "cuda" else None,
            dtype=dtype,
            attn_implementation=attn_impl,
        )

    @bentoml.api(route=f"/run/{MODEL_ID}/clone")
    async def clone(
        self,
        text: str,
        ref_audio: Path,
        language: Optional[str] = None,
        ref_text: Optional[str] = None,
        temperature: Optional[float] = 0.3,
        top_k: Optional[int] = 20,
        top_p: Optional[float] = 0.9,
        max_new_tokens: Optional[int] = 4096,
        repetition_penalty: Optional[float] = 2.0,
        subtalker_do_sample: Optional[bool] = True,
        subtalker_temperature: Optional[float] = 0.1,
        subtalker_top_k: Optional[int] = 20,
        subtalker_top_p: Optional[float] = 1.0,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        gen_cfg = dict(
            temperature=float(temperature or 0.3),
            top_k=int(top_k or 20),
            top_p=float(top_p or 0.9),
            max_new_tokens=int(max_new_tokens or 4096),
            repetition_penalty=float(repetition_penalty or 2.0),
            subtalker_do_sample=bool(subtalker_do_sample if subtalker_do_sample is not None else True),
            subtalker_temperature=float(subtalker_temperature or 0.1),
            subtalker_top_k=int(subtalker_top_k or 20),
            subtalker_top_p=float(subtalker_top_p or 1.0),
        )

        wavs, sr = self.model.generate_voice_clone(
            text=text,
            language=language or "Vietnamese",
            ref_audio=str(ref_audio),
            ref_text=ref_text or "",
            **gen_cfg,
        )

        # wavs is typically a list of 1D numpy arrays or tensors
        wav = wavs[0]
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32)

        out = io.BytesIO()
        sf.write(out, wav, int(sr), format="WAV")
        return out.getvalue()
