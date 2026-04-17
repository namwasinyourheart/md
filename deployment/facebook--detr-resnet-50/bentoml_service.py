import io
import os
import random
from pathlib import Path
from typing import List, Optional, Annotated

import bentoml
import torch
from pydantic import BaseModel
from PIL import Image, ImageDraw, ImageFont
from transformers import pipeline
from bentoml.validators import ContentType


MODEL_ID_50 = "facebook/detr-resnet-50"
MODEL_ID_101 = "facebook/detr-resnet-101"


# ---------- Schemas ----------

class Box(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float


class DetectPrediction(BaseModel):
    label: str
    score: float
    box: Box


class DetectResponse(BaseModel):
    predictions: List[DetectPrediction]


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
        # Login is optional for public models
        pass


def _select_pipeline(model_name: str, device: str):
    name = (model_name or "").strip().lower()
    if name in {"detr-resnet-50", "facebook/detr-resnet-50"}:
        return pipeline(
            task="object-detection",
            model=MODEL_ID_50,
            device=0 if device == "cuda" else -1,
        )
    elif name in {"detr-resnet-101", "facebook/detr-resnet-101"}:
        return pipeline(
            task="object-detection",
            model=MODEL_ID_101,
            device=0 if device == "cuda" else -1,
        )
    # default
    return pipeline(
        task="object-detection",
        model=MODEL_ID_50,
        device=0 if device == "cuda" else -1,
    )


# ---------- Service ----------

@bentoml.service
class DetrService:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Lazy initialize per model on first use to save memory
        self._pipes = {}

    def _get_pipe(self, model: str):
        key = (model or MODEL_ID_50)
        if key not in self._pipes:
            self._pipes[key] = _select_pipeline(model, self.device)
        return self._pipes[key]

    @bentoml.api(route=f"/run/{MODEL_ID_50}/detect-file")
    async def detect_file(
        self,
        image: Path,
        model: Optional[str] = "detr-resnet-50",
        threshold: Optional[float] = 0.0,
    ) -> DetectResponse:
        pil_img = Image.open(image).convert("RGB")
        pipe = self._get_pipe(model or "detr-resnet-50")
        results = pipe(pil_img)

        preds: List[DetectPrediction] = []
        thr = float(threshold or 0.0)
        for r in results:
            if r.get("score", 0.0) < thr:
                continue
            box = r.get("box", {})
            preds.append(
                DetectPrediction(
                    label=str(r.get("label", "")),
                    score=float(r.get("score", 0.0)),
                    box=Box(
                        xmin=float(box.get("xmin", 0.0)),
                        ymin=float(box.get("ymin", 0.0)),
                        xmax=float(box.get("xmax", 0.0)),
                        ymax=float(box.get("ymax", 0.0)),
                    ),
                )
            )
        return DetectResponse(predictions=preds)

    @bentoml.api(route=f"/run/{MODEL_ID_50}/annotate-file")
    async def annotate_file(
        self,
        image: Path,
        model: Optional[str] = "detr-resnet-50",
        threshold: Optional[float] = 0.0,
    ) -> Annotated[bytes, ContentType("image/png")]:
        pil_img = Image.open(image).convert("RGB")
        pipe = self._get_pipe(model or "detr-resnet-50")
        results = pipe(pil_img)

        draw = ImageDraw.Draw(pil_img)
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None  # type: ignore

        w, h = pil_img.size
        line_w = max(2, int(0.003 * (w + h)))

        colors = [
            "#ff7f7f",
            "#ff7fbf",
            "#ff7fff",
            "#bf7fff",
            "#7f7fff",
            "#7fbfff",
            "#7fffff",
            "#7fffbf",
            "#7fff7f",
            "#bfff7f",
            "#ffff7f",
            "#ffbf7f",
        ]

        thr = float(threshold or 0.0)
        for r in results:
            if r.get("score", 0.0) < thr:
                continue
            c = random.choice(colors)
            box = r.get("box", {})
            xmin = float(box.get("xmin", 0.0))
            ymin = float(box.get("ymin", 0.0))
            xmax = float(box.get("xmax", 0.0))
            ymax = float(box.get("ymax", 0.0))
            draw.rectangle([(xmin, ymin), (xmax, ymax)], outline=c, width=line_w)
            label = f"{r.get('label','')}: {round(float(r.get('score',0.0))*100,1)}%"
            if font is not None:
                # Use textbbox (Pillow >= 8.0). Fallback to font metrics if unavailable.
                try:
                    tb = draw.textbbox((xmin, ymin), label, font=font)
                    tw, th = float(tb[2] - tb[0]), float(tb[3] - tb[1])
                except Exception:
                    try:
                        # Older API
                        tw, th = font.getsize(label)  # type: ignore[attr-defined]
                    except Exception:
                        tw, th = float(len(label) * 7), 12.0

                y0 = max(0.0, ymin - th - 2)
                # text background
                draw.rectangle([(xmin, y0), (xmin + tw + 4, y0 + th + 2)], fill=c)
                draw.text((xmin + 2, y0 + 1), label, fill="black", font=font)
            else:
                draw.text((xmin, ymin), label, fill=c)

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
