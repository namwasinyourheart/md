import io
import os
from pathlib import Path
from typing import List, Optional, Annotated

import bentoml
import torch
from pydantic import BaseModel
from PIL import Image, ImageDraw
from transformers import Sam3Model, Sam3Processor
from bentoml.validators import ContentType

MODEL_ID = "facebook/sam3"


# ---------- Schemas ----------

class SegmentRequest(BaseModel):
    text: str
    threshold: float = 0.45
    mask_threshold: float = 0.5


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
        # public model works without login
        pass


def overlay_masks(base: Image.Image, masks: torch.Tensor, alpha: float = 0.5) -> Image.Image:
    if masks is None:
        return base
    img = base.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Normalize masks to [N, H, W]
    if isinstance(masks, torch.Tensor):
        m = masks.detach().cpu()
    else:
        raise ValueError("masks must be a torch.Tensor")
    if m.ndim == 4:
        # e.g. [1, N, H, W] or [N, 1, H, W]
        if m.shape[0] == 1:
            m = m[0]
        if m.shape[1] == 1 and m.ndim == 4:
            m = m[:, 0]
    if m.ndim == 2:
        m = m.unsqueeze(0)

    # simple distinct colors
    palette: List[tuple[int, int, int]] = [
        (255, 99, 132),
        (54, 162, 235),
        (255, 206, 86),
        (75, 192, 192),
        (153, 102, 255),
        (255, 159, 64),
        (0, 204, 153),
        (255, 102, 204),
        (102, 255, 102),
        (102, 178, 255),
    ]

    W, H = img.size
    for i in range(m.shape[0]):
        color = palette[i % len(palette)]
        # Convert mask to binary image
        mask = (m[i] > 0).to(torch.uint8).numpy() * int(255 * alpha)
        mask_img = Image.fromarray(mask, mode="L").resize((W, H))
        color_img = Image.new("RGBA", (W, H), (*color, 0))
        color_img.putalpha(mask_img)
        overlay = Image.alpha_composite(overlay, color_img)

    return Image.alpha_composite(img, overlay).convert("RGB")


# ---------- Service ----------

@bentoml.service
class Sam3ImageSegService:
    def __init__(self):
        setup_environment()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Load once
        self.processor = Sam3Processor.from_pretrained(MODEL_ID)
        self.model = Sam3Model.from_pretrained(MODEL_ID).to(self.device)

    @bentoml.api(route=f"/run/{MODEL_ID}/segment-file")
    async def segment_file(
        self,
        image: Path,
        text: str,
        threshold: Optional[float] = 0.45,
        mask_threshold: Optional[float] = 0.5,
    ) -> Annotated[bytes, ContentType("image/png")]:
        pil = Image.open(image).convert("RGB")
        inputs = self.processor(images=pil, text=text, return_tensors="pt")
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        processed = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=float(threshold or 0.45),
            mask_threshold=float(mask_threshold or 0.5),
            target_sizes=inputs.get("original_sizes").tolist(),
        )[0]

        masks = processed.get("masks")
        annotated = overlay_masks(pil, masks, alpha=0.5)

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        return buf.getvalue()
