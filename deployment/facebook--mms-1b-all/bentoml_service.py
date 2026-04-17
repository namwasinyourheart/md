import os
from pathlib import Path
from typing import Optional

import bentoml
import torch
import soundfile as sf
import numpy as np
from pydantic import BaseModel
from transformers import AutoProcessor, Wav2Vec2ForCTC

MODEL_ID = "facebook/mms-1b-all"


# ---------- Schemas ----------

class TranscribeRequest(BaseModel):
    language: Optional[str] = None  # ISO-639-3 code, e.g., "eng", "fra", ...


class TranscribeResponse(BaseModel):
    text: str
    language: Optional[str] = None


# ---------- Utils ----------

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


def load_audio_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        # Lazy import to avoid adding hard deps; torchaudio often available
        try:
            import torchaudio

            waveform = torch.from_numpy(audio).unsqueeze(0)
            resampler = torchaudio.transforms.Resample(sr, 16000)
            audio = resampler(waveform).squeeze(0).numpy()
        except Exception:
            # Fallback: naive resample using numpy (lower quality but avoids extra deps)
            import numpy as np

            duration = audio.shape[0] / sr
            t_old = np.linspace(0, duration, audio.shape[0], endpoint=False)
            t_new = np.linspace(0, duration, int(duration * 16000), endpoint=False)
            audio = np.interp(t_new, t_old, audio).astype(np.float32)
    return audio


# ---------- Service ----------

@bentoml.service
class MmsAsrService:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).to(self.device)
        self.current_lang: Optional[str] = None

    def _ensure_language(self, lang: Optional[str]):
        # Default tokenizer/model language is English (eng) for decoding.
        if not lang:
            return
        lang = lang.strip()
        if self.current_lang == lang:
            return
        # Switch tokenizer language and model adapter
        self.processor.tokenizer.set_target_lang(lang)
        # load_adapter is a model method to switch language-specific adapter
        self.model.load_adapter(lang)
        self.current_lang = lang

    @bentoml.api(route=f"/run/{MODEL_ID}/transcribe-file")
    async def transcribe_file(self, file: Path, language: Optional[str] = None) -> TranscribeResponse:
        try:
            audio = load_audio_16k(file)
            self._ensure_language(language)

            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits
            ids = torch.argmax(logits, dim=-1)[0]
            text = self.processor.decode(ids)
            return TranscribeResponse(text=text, language=language)
        except Exception as e:
            return TranscribeResponse(text=f"Error: {e}", language=language)
