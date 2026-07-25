import os
from pathlib import Path
from typing import Optional, Annotated, List

import bentoml
import torch

MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"


# ---------- Schemas ----------

class TranscribeRequest:
    target_lang: Optional[str] = "en-US"
    strip_lang_tags: Optional[bool] = True
    att_context_size: Optional[List[int]] = None


# ---------- Utils ----------

def setup_environment() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    try:
        from huggingface_hub import login
        token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
        if token:
            login(token=token)
    except Exception:
        pass


# ---------- Service ----------

@bentoml.service(
    traffic={"timeout": 300},
    resources={"gpu": 1, "gpu_type": "nvidia"},
)
class NemotronASRService:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        import nemo.collections.asr as nemo_asr

        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=MODEL_ID)
        self.model.set_inference_prompt("vi-VN") 
        self.model = self.model.to(self.device)
        self.model.eval()

    @bentoml.api(route=f"/run/{MODEL_ID}/transcribe")
    async def transcribe(
        self,
        audio: Annotated[Path, bentoml.validators.ContentType("audio/wav")],
        target_lang: Optional[str] = "en-US",
        strip_lang_tags: Optional[bool] = True,
        att_context_size: Optional[List[int]] = None,
    ) -> str:
        if att_context_size is not None:
            if hasattr(self.model.encoder, "set_default_att_context_size"):
                self.model.encoder.set_default_att_context_size(att_context_size=att_context_size)

        transcriptions = self.model.transcribe(
            audio=[str(audio)],
            batch_size=1,
            return_hypotheses=False,
            # target_lang=target_lang or "en-US",
            # override_config={
            #     "target_lang": target_lang or "en-US"
            # },
        )

        if strip_lang_tags and transcriptions:
            import re
            transcriptions = [re.sub(r'\s*<[a-z]{2}-[A-Z]{2}>', '', t) for t in transcriptions]

        return transcriptions[0] if transcriptions else ""


    # @bentoml.api(route=f"/run/{MODEL_ID}/transcribe")
    # def transcribe(
    #     self,
    #     audio: Annotated[Path, bentoml.validators.ContentType("audio/wav")],
    #     target_lang: Optional[str] = "en-US",
    #     strip_lang_tags: Optional[bool] = True,
    #     att_context_size: Optional[List[int]] = None,
    # ) -> str:
        
    #     # 1. Set the attention context size if provided
    #     if att_context_size is not None:
    #         if hasattr(self.model.encoder, "set_default_att_context_size"):
    #             self.model.encoder.set_default_att_context_size(att_context_size=att_context_size)

    #     # 2. Set the language prompt before transcribing (Use "auto" for auto-detection)
    #     prompt_lang = target_lang if target_lang else "en-US"
    #     if hasattr(self.model, "set_inference_prompt"):
    #         self.model.set_inference_prompt(prompt_lang)
            
    #     # 3. (Optional) Let NeMo natively strip the language tags during decoding
    #     if hasattr(self.model, "decoding") and hasattr(self.model.decoding, "set_strip_lang_tags"):
    #         self.model.decoding.set_strip_lang_tags(strip_lang_tags)

    #     # 4. Transcribe
    #     transcriptions = self.model.transcribe(
    #         audio=[str(audio)],
    #         batch_size=1,
    #         return_hypotheses=False,
    #     )

    #     # 5. Fallback Regex stripping if the native stripping isn't supported by the model version
    #     if strip_lang_tags and transcriptions:
    #         import re
    #         transcriptions = [re.sub(r'\s*<[a-z]{2}-[A-Z]{2}>', '', t) for t in transcriptions]

    #     return transcriptions[0] if transcriptions else ""
