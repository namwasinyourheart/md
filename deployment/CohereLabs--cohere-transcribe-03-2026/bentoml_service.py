import torch
import bentoml
from bentoml.io import Multipart, File, Text
from transformers import AutoProcessor, CohereAsrForConditionalGeneration
from transformers.audio_utils import load_audio
from pydantic import BaseModel
from fastapi import Request, UploadFile
import tempfile
import base64
import io
import requests
from pathlib import Path

MODEL_ID = "CohereLabs/cohere-transcribe-03-2026"


# ---------- Request / Response Schemas ----------

class TranscribeRequest(BaseModel):
    url: str = None
    base64: str = None
    language: str = "en"


class TranscribeResponse(BaseModel):
    text: str


# ---------- Service Definition ----------

@bentoml.service
class CohereTranscribeService:

    def __init__(self):

        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = CohereAsrForConditionalGeneration.from_pretrained(MODEL_ID, device_map="auto")

    @bentoml.api(
        route=f"/run/{MODEL_ID}/transcribe-file",
    )
    async def transcribe_file(self, file: Path, language: str):
        try:
            audio = load_audio(str(file), sampling_rate=16000)
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", language=language)
            inputs.to(self.model.device, dtype=self.model.dtype)
            outputs = self.model.generate(**inputs, max_new_tokens=10000)
            text = self.processor.decode(outputs, skip_special_tokens=True)[0]

            print("text", text)

            return TranscribeResponse(text=text)
        except Exception as e:
            return TranscribeResponse(text=f"Error: {str(e)}")

    @bentoml.api(route=f"/run/{MODEL_ID}/transcribe")
    async def transcribe(self, request: TranscribeRequest) -> TranscribeResponse:
        try:
            if request.url:
                # Download audio from URL
                response = requests.get(request.url)
                response.raise_for_status()
                audio_bytes = response.content
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                audio = load_audio(tmp_path, sampling_rate=16000)
            elif request.base64:
                # Decode base64 audio
                audio_bytes = base64.b64decode(request.base64)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                audio = load_audio(tmp_path, sampling_rate=16000)
            else:
                raise ValueError("Provide either 'url' or 'base64'")
            
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", language=request.language)
            inputs.to(self.model.device, dtype=self.model.dtype)
            outputs = self.model.generate(**inputs, max_new_tokens=10000)
            text = self.processor.decode(outputs, skip_special_tokens=True)
            return TranscribeResponse(text=text)
        except Exception as e:
            return TranscribeResponse(text=f"Error: {str(e)}")

def setup_environment() -> None:
    import os
    from dotenv import load_dotenv
    _ = load_dotenv()

    from huggingface_hub import login
    login(token=os.environ['HUGGINGFACEHUB_API_TOKEN'])

