import torch
import bentoml
from gliner2 import GLiNER2
from pydantic import BaseModel
from fastapi import Request

MODEL_ID = "fastino/gliner2-large-v1"


# ---------- Request / Response Schemas ----------

class EntityExtractionRequest(BaseModel):
    text: str
    labels: dict  # e.g., {"medication": "Names of drugs...", "dosage": "Specific amounts..."}


class EntityExtractionResponse(BaseModel):
    entities: dict  # e.g., {"medication": ["ibuprofen"], "dosage": ["400mg"]}


class TextClassificationRequest(BaseModel):
    text: str
    labels: dict  # e.g., {"sentiment": ["positive", "negative", "neutral"]} or for multi-label


class TextClassificationResponse(BaseModel):
    classification: dict  # e.g., {"sentiment": "negative"} or {"aspects": ["camera", "performance"]}


class StructuredExtractionRequest(BaseModel):
    text: str
    schema: dict  # e.g., {"transaction": ["broker::str::..."]}


class StructuredExtractionResponse(BaseModel):
    structured_data: dict  # e.g., {"transaction": [{"broker": "Goldman Sachs", ...}]}


class MultiTaskRequest(BaseModel):
    text: str
    schema: dict  # Flexible schema as per GLiNER2 multi-task


class MultiTaskResponse(BaseModel):
    results: dict  # e.g., {"entities": {...}, "classification": {...}, "structured": {...}}



# ---------- Service Definition ----------

@bentoml.service
class GLiNER2Service:

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.extractor = GLiNER2.from_pretrained(MODEL_ID)

    @bentoml.api(route=f"/run/{MODEL_ID}/extract-entities")
    async def extract_entities(self, request: EntityExtractionRequest) -> EntityExtractionResponse:
        try:
            result = self.extractor.extract_entities(request.text, request.labels)
            return EntityExtractionResponse(entities=result)
        except Exception as e:
            return EntityExtractionResponse(entities={"error": str(e)})

    @bentoml.api(route=f"/run/{MODEL_ID}/classify-text")
    async def classify_text(self, request: TextClassificationRequest) -> TextClassificationResponse:
        try:
            result = self.extractor.classify_text(request.text, request.labels)
            return TextClassificationResponse(classification=result)
        except Exception as e:
            return TextClassificationResponse(classification={"error": str(e)})

    @bentoml.api(route=f"/run/{MODEL_ID}/extract-json")
    async def extract_json(self, request: StructuredExtractionRequest) -> StructuredExtractionResponse:
        try:
            result = self.extractor.extract_json(request.text, request.schema)
            return StructuredExtractionResponse(structured_data=result)
        except Exception as e:
            return StructuredExtractionResponse(structured_data={"error": str(e)})