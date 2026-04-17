import os
from pathlib import Path
from typing import List, Optional, Dict

import bentoml
import torch
from pydantic import BaseModel
from PIL import Image
from transformers import (
    LayoutLMv3ForTokenClassification,
    LayoutLMv3ForQuestionAnswering,
    LayoutLMv3ForSequenceClassification,
    LayoutLMv3Processor,
)

MODEL_ID = "microsoft/layoutlmv3-base"


# ---------- Schemas ----------

class TokenEntity(BaseModel):
    token: str
    label: str
    score: float


class TokenClassifyResponse(BaseModel):
    entities: List[TokenEntity]


class QaResponse(BaseModel):
    answer: str
    start: int
    end: int
    tokens: List[str]
    start_char: Optional[int] = None
    end_char: Optional[int] = None


class ClassifyResponse(BaseModel):
    label_id: int
    scores: List[float]


# Additional schemas for advanced usage
class BBox(BaseModel):
    left: int
    top: int
    right: int
    bottom: int


class AdvancedTokenEntity(BaseModel):
    token: str
    label: str
    score: float
    bbox: Optional[BBox] = None


class TokenClassifyAdvancedResponse(BaseModel):
    entities: List[AdvancedTokenEntity]


class OcrlessRequest(BaseModel):
    words: List[str]
    boxes: List[List[int]]  # [[l,t,r,b], ...] in 0-1000 LayoutLM coordinate space
    width: Optional[int] = None
    height: Optional[int] = None
    threshold: Optional[float] = 0.0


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


# ---------- Service ----------

@bentoml.service
class LayoutLMv3TokenClassifier:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = LayoutLMv3Processor.from_pretrained(MODEL_ID, apply_ocr=True)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_ID).to(self.device)
        self.id2label = self.model.config.id2label
        # Lazy init for other heads
        self._qa_model: Optional[LayoutLMv3ForQuestionAnswering] = None
        self._clf_model: Optional[LayoutLMv3ForSequenceClassification] = None

    # ---------- Internal helpers ----------
    def _run_token_classify(self, file: Path, threshold: float = 0.0) -> TokenClassifyResponse:
        image = Image.open(file).convert("RGB")
        encoding = self.processor(image, return_tensors="pt")
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits  # [batch, seq, num_labels]
            probs = torch.softmax(logits, dim=-1)
            pred_ids = logits.argmax(dim=-1)

        input_ids = encoding["input_ids"][0].tolist()
        tokens = self.processor.tokenizer.convert_ids_to_tokens(input_ids)
        preds = pred_ids[0].tolist()
        confs = probs[0, range(len(preds)), preds].tolist()

        entities: List[TokenEntity] = []
        for tok, pid, score in zip(tokens, preds, confs):
            if float(score) < float(threshold or 0.0):
                continue
            label = self.id2label.get(pid, str(pid))
            entities.append(TokenEntity(token=tok, label=label, score=float(score)))

        return TokenClassifyResponse(entities=entities)

    def _run_token_classify_advanced(self, file: Path, threshold: float = 0.0) -> TokenClassifyAdvancedResponse:
        image = Image.open(file).convert("RGB")
        encoding = self.processor(image, return_tensors="pt")
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_ids = logits.argmax(dim=-1)

        input_ids = encoding["input_ids"][0].tolist()
        tokens = self.processor.tokenizer.convert_ids_to_tokens(input_ids)
        preds = pred_ids[0].tolist()
        confs = probs[0, range(len(preds)), preds].tolist()
        bboxes = encoding.get("bbox")
        boxes = bboxes[0].tolist() if bboxes is not None else [[0, 0, 0, 0]] * len(tokens)

        entities: List[AdvancedTokenEntity] = []
        for tok, pid, score, bb in zip(tokens, preds, confs, boxes):
            if float(score) < float(threshold or 0.0):
                continue
            label = self.id2label.get(pid, str(pid))
            bbox = BBox(left=int(bb[0]), top=int(bb[1]), right=int(bb[2]), bottom=int(bb[3])) if bb else None
            entities.append(AdvancedTokenEntity(token=tok, label=label, score=float(score), bbox=bbox))

        return TokenClassifyAdvancedResponse(entities=entities)

    @bentoml.api(route=f"/run/{MODEL_ID}/token-classify-file")
    async def token_classify_file(self, file: Path, threshold: Optional[float] = 0.0) -> TokenClassifyResponse:
        # Expect an image file (png/jpg/pdf page rasterized). Processor with apply_ocr runs Tesseract inside.
        return self._run_token_classify(file, float(threshold or 0.0))

    # (Removed article-named alias endpoints to keep only unique routes)

    # Advanced token classification with bboxes and threshold
    @bentoml.api(route=f"/run/{MODEL_ID}/token-classify-advanced-file")
    async def token_classify_advanced_file(self, file: Path, threshold: Optional[float] = 0.0) -> TokenClassifyAdvancedResponse:
        return self._run_token_classify_advanced(file, float(threshold or 0.0))

    # Batch token classification (advanced per file)
    @bentoml.api(route=f"/run/{MODEL_ID}/token-classify-batch")
    async def token_classify_batch(self, files: List[Path], threshold: Optional[float] = 0.0) -> Dict[str, List[AdvancedTokenEntity]]:
        results: Dict[str, List[AdvancedTokenEntity]] = {}
        thr = float(threshold or 0.0)
        for f in files:
            adv = self._run_token_classify_advanced(f, thr)
            results[Path(f).name] = adv.entities
        return results

    # OCR-less token classification: provide words + boxes directly (LayoutLM 0-1000 box space)
    @bentoml.api(route=f"/run/{MODEL_ID}/token-classify-ocrless")
    async def token_classify_ocrless(self, request: OcrlessRequest) -> TokenClassifyAdvancedResponse:
        # Build encoding from words + boxes only (no image). Some processors support this path.
        encoding = self.processor(words=request.words, boxes=request.boxes, return_tensors="pt")
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_ids = logits.argmax(dim=-1)

        preds = pred_ids[0].tolist()
        confs = probs[0, range(len(preds)), preds].tolist()

        entities: List[AdvancedTokenEntity] = []
        thr = float(request.threshold or 0.0)
        for tok, pid, score, bb in zip(request.words, preds, confs, request.boxes):
            if float(score) < thr:
                continue
            label = self.id2label.get(pid, str(pid))
            bbox = BBox(left=int(bb[0]), top=int(bb[1]), right=int(bb[2]), bottom=int(bb[3]))
            entities.append(AdvancedTokenEntity(token=tok, label=label, score=float(score), bbox=bbox))

        return TokenClassifyAdvancedResponse(entities=entities)

    @bentoml.api(route=f"/run/{MODEL_ID}/qa-file")
    async def qa_file(self, file: Path, question: str) -> QaResponse:
        image = Image.open(file).convert("RGB")
        encoding = self.processor(image, question, return_tensors="pt", return_offsets_mapping=True)
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in encoding.items()}

        if self._qa_model is None:
            self._qa_model = LayoutLMv3ForQuestionAnswering.from_pretrained(MODEL_ID).to(self.device)

        with torch.no_grad():
            outputs = self._qa_model(**inputs)
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits

        start = int(torch.argmax(start_logits, dim=-1)[0].item())
        end = int(torch.argmax(end_logits, dim=-1)[0].item()) + 1

        input_ids = encoding["input_ids"][0].tolist()
        tokens = self.processor.tokenizer.convert_ids_to_tokens(input_ids)
        answer_tokens = tokens[start:end]
        answer = self.processor.tokenizer.convert_tokens_to_string(answer_tokens)

        # Try to compute character offsets if available
        start_char = None
        end_char = None
        try:
            if "offset_mapping" in encoding:
                offsets = encoding["offset_mapping"][0].tolist()
                if start < len(offsets) and (end - 1) < len(offsets):
                    start_char = int(offsets[start][0])
                    end_char = int(offsets[end - 1][1])
        except Exception:
            pass

        return QaResponse(answer=answer, start=start, end=end, tokens=tokens, start_char=start_char, end_char=end_char)

    # (Removed QA alias endpoint)

    @bentoml.api(route=f"/run/{MODEL_ID}/classify-file")
    async def classify_file(self, file: Path) -> ClassifyResponse:
        image = Image.open(file).convert("RGB")
        encoding = self.processor(image, return_tensors="pt")
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in encoding.items()}

        if self._clf_model is None:
            self._clf_model = LayoutLMv3ForSequenceClassification.from_pretrained(MODEL_ID).to(self.device)

        with torch.no_grad():
            logits = self._clf_model(**inputs).logits  # [B, num_labels]
            probs = torch.softmax(logits, dim=-1)[0]

        label_id = int(torch.argmax(probs).item())
        scores = [float(x) for x in probs.tolist()]
        return ClassifyResponse(label_id=label_id, scores=scores)

    # (Removed classification alias endpoint)
