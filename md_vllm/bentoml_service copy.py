import torch
import bentoml
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
from pydantic import BaseModel

MODEL_ID = "facebook/m2m100_1.2B"


# ---------- Request / Response Schemas ----------

class TranslationRequest(BaseModel):
    text: str
    src_lang: str
    tgt_lang: str


class TranslationResponse(BaseModel):
    translation: str
    source_language: str
    target_language: str


# ---------- Service Definition ----------

@bentoml.service
class TranslationService:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = M2M100ForConditionalGeneration.from_pretrained(
            MODEL_ID
        ).to(self.device)
        self.tokenizer = M2M100Tokenizer.from_pretrained(MODEL_ID)

    @bentoml.api
    def translate(self, text: str, src_lang: str, tgt_lang: str) -> TranslationResponse:

        self.tokenizer.src_lang = src_lang
        encoded = self.tokenizer(
            text,
            return_tensors="pt"
        ).to(self.device)

        generated_tokens = self.model.generate(
            **encoded,
            forced_bos_token_id=self.tokenizer.get_lang_id(tgt_lang),
            max_length=128,
        )

        result = self.tokenizer.batch_decode(
            generated_tokens,
            skip_special_tokens=True
        )[0]

        return TranslationResponse(
            translation=result,
            source_language=src_lang,
            target_language=tgt_lang
        )