import tempfile
import torch
import bentoml
from pyannote.audio import Pipeline
from pydantic import BaseModel
from typing import List, Dict, Any
import torchaudio
import base64
import io

from bentoml.io import File


MODEL_ID = "pyannote/speaker-diarization-3.1"

def setup_environment() -> None:
    import os
    # from dotenv import load_dotenv
    # _ = load_dotenv()

    from huggingface_hub import login
    login(token=os.environ['HUGGINGFACEHUB_API_TOKEN'])
   
setup_environment()

# ---------- Request / Response Schemas ----------

class DiarizationRequest(BaseModel):
    audio_bytes: str  # base64 encoded audio
    sample_rate: int

class DiarizationResponse(BaseModel):
    segments: List[Dict[str, Any]]  # list of {"start": float, "end": float, "speaker": str}


# ---------- Service Definition ----------
import pathlib

import subprocess

def print_ffmpeg_version():
    result = subprocess.run(
        ["ffmpeg", "-version"],
        capture_output=True,
        text=True
    )
    print(result.stdout)



@bentoml.service
class DiarizationService:

    def __init__(self):
        # self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.pipeline = Pipeline.from_pretrained(
            MODEL_ID,
            # use_auth_token="HUGGINGFACE_ACCESS_TOKEN_GOES_HERE"
        ).to(self.device)

    @bentoml.api(route=f"/run/{MODEL_ID}")
    def diarize(
        self,
        audio_file: pathlib.Path
    ):
        waveform, sr = torchaudio.load(audio_file)

        print("sample rate:", sr)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        
        # print_ffmpeg_version()
        diarization = self.pipeline(
            # audio_file,
            {
            "waveform": waveform,
            "sample_rate": sr,
            # "num_speakers": 2,    
            }
        )
        
        # print("diarization", diarization)

        segments = []

        for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
            segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })

        return DiarizationResponse(segments=segments)
