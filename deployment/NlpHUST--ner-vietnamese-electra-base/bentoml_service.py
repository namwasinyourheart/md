import torch
import bentoml
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
from pydantic import BaseModel
from fastapi import Request

MODEL_ID = "NlpHUST/ner-vietnamese-electra-base"


# ---------- Request / Response Schemas ----------

class NerRequest(BaseModel):
    text: str


class NerResponse(BaseModel):
    entities: list


# ---------- Service Definition ----------

@bentoml.service
class NerService:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
        self.nlp = pipeline("ner", model=self.model, tokenizer=self.tokenizer, aggregation_strategy="simple")

    @bentoml.api(route=f"/run/{MODEL_ID}")
    async def ner(self, request: NerRequest) -> NerResponse:
        try: 
            ner_results = self.nlp(request.text)
            # Convert numpy types to Python types for Pydantic serialization
            entities = []
            for entity in ner_results:
                entities.append({
                    'entity_group': entity['entity_group'],
                    'score': float(entity['score']),
                    'word': entity['word'],
                    'start': entity['start'],
                    'end': entity['end']
                })
            return NerResponse(entities=entities)
        except Exception as e:
            return NerResponse(entities=[{"error": str(e)}])