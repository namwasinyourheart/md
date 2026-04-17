import tempfile
import torch
import bentoml
from pyannote.audio import Model
from pyannote.audio.pipelines import VoiceActivityDetection
from pydantic import BaseModel
from typing import List, Dict
import os
MODEL_ID = "pyannote/segmentation-3.0"

def setup_environment() -> None:
    import os
    # from dotenv import load_dotenv
    # _ = load_dotenv()

    from huggingface_hub import login
    login(token=os.environ['HUGGINGFACEHUB_API_TOKEN'])
   
setup_environment()


# ---------- Request / Response Schemas ----------

class VADRequest(BaseModel):
    audio_bytes: bytes

class VADResponse(BaseModel):
    segments: List[Dict[str, float]]  # list of {"start": float, "end": float}


# ---------- Service Definition ----------

@bentoml.service
class VADService:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Model.from_pretrained(
            MODEL_ID,
            # use_auth_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
        ).to(self.device)
        self.pipeline = VoiceActivityDetection(segmentation=self.model)
        HYPER_PARAMETERS = {
            # remove speech regions shorter than that many seconds.
            "min_duration_on": 0.0,
            # fill non-speech regions shorter than that many seconds.
            "min_duration_off": 0.0
        }
        self.pipeline.instantiate(HYPER_PARAMETERS)

    @bentoml.api(route=f"/run/@infyinfi/{MODEL_ID}")
    def detect(self, request: VADRequest) -> VADResponse:
        # Save audio bytes to a temporary wav file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(request.audio_bytes)
            temp_file_path = temp_file.name

        # Run VAD
        vad = self.pipeline(temp_file_path)

        # Convert annotation to list of segments
        segments = []
        for segment in vad.get_timeline():
            segments.append({"start": segment.start, "end": segment.end})

        return VADResponse(segments=segments)