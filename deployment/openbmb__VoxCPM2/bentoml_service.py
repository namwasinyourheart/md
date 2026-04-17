import io
import os
from pathlib import Path
from typing import Optional, Annotated, Any

import bentoml
import numpy as np
import torch
import soundfile as sf
from bentoml.validators import ContentType
from fastapi import HTTPException

try:
    from voxcpm import VoxCPM
except Exception as e:
    raise RuntimeError("voxcpm must be installed: pip install voxcpm") from e

try:
    from huggingface_hub import snapshot_download, hf_hub_download
except Exception as e:
    raise RuntimeError("huggingface_hub must be installed") from e


MODEL_ID = "openbmb/VoxCPM2"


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


def ensure_model_downloaded(model_id: str) -> str:
    """Pre-download model to ensure all files are available."""
    print(f"Ensuring model {model_id} is downloaded...")
    try:
        # Download the entire model repo
        cache_dir = snapshot_download(
            model_id,
            repo_type="model",
            local_files_only=False,
        )
        print(f"Model downloaded to: {cache_dir}")
        
        # List files to debug
        import glob
        files = glob.glob(f"{cache_dir}/**/*", recursive=True)
        print(f"Files in cache: {[f for f in files if os.path.isfile(f)]}")
        
        return cache_dir
    except Exception as e:
        print(f"Error downloading model: {e}")
        raise


@bentoml.service
class VoxCPM2Service:
    def __init__(self):
        setup_environment()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading VoxCPM2 from {MODEL_ID} to {device} ...")

        # Pre-download model to handle safetensors format
        cache_dir = ensure_model_downloaded(MODEL_ID)
        
        load_denoiser = os.environ.get("VOXCPM_LOAD_DENOISER", "false").lower() == "true"

        self.model = VoxCPM.from_pretrained(
            MODEL_ID,
            load_denoiser=load_denoiser,
        )
        self.sample_rate = self.model.tts_model.sample_rate
        print("VoxCPM2 loaded successfully!")

    @bentoml.api(route="/run/openbmb/VoxCPM2/generate")
    async def generate(
        self,
        text: str,
        cfg_value: Optional[float] = 2.0,
        inference_timesteps: Optional[int] = 10,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        text = self._require_text(text)
        cfg_value = self._to_float(cfg_value, default=2.0)
        inference_timesteps = self._to_int(inference_timesteps, default=10)

        try:
            wav = self.model.generate(
                text=text,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Generation failed: {type(exc).__name__}: {exc}") from exc

        return self._wav_to_bytes(wav)

    @bentoml.api(route="/run/openbmb/VoxCPM2/clone")
    async def clone(
        self,
        text: str,
        reference_wav_path: Path,
        cfg_value: Optional[float] = 2.0,
        inference_timesteps: Optional[int] = 10,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        text = self._require_text(text)
        cfg_value = self._to_float(cfg_value, default=2.0)
        inference_timesteps = self._to_int(inference_timesteps, default=10)

        ref_path = str(reference_wav_path)
        if not reference_wav_path.exists():
            raise HTTPException(status_code=400, detail=f"Reference audio file does not exist: {ref_path}")

        try:
            wav = self.model.generate(
                text=text,
                reference_wav_path=ref_path,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Cloning failed: {type(exc).__name__}: {exc}") from exc

        return self._wav_to_bytes(wav)

    @bentoml.api(route="/run/openbmb/VoxCPM2/ultimate_clone")
    async def ultimate_clone(
        self,
        text: str,
        reference_wav_path: Path,
        prompt_text: str,
        cfg_value: Optional[float] = 2.0,
        inference_timesteps: Optional[int] = 10,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        text = self._require_text(text)
        prompt_text = self._require_text(prompt_text)
        cfg_value = self._to_float(cfg_value, default=2.0)
        inference_timesteps = self._to_int(inference_timesteps, default=10)

        ref_path = str(reference_wav_path)
        if not reference_wav_path.exists():
            raise HTTPException(status_code=400, detail=f"Reference audio file does not exist: {ref_path}")

        try:
            wav = self.model.generate(
                text=text,
                prompt_wav_path=ref_path,
                prompt_text=prompt_text,
                reference_wav_path=ref_path,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ultimate cloning failed: {type(exc).__name__}: {exc}") from exc

        return self._wav_to_bytes(wav)

    @bentoml.api(route="/run/openbmb/VoxCPM2/generate_streaming")
    async def generate_streaming(
        self,
        text: str,
        cfg_value: Optional[float] = 2.0,
        inference_timesteps: Optional[int] = 10,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        text = self._require_text(text)
        cfg_value = self._to_float(cfg_value, default=2.0)
        inference_timesteps = self._to_int(inference_timesteps, default=10)

        try:
            chunks = []
            for chunk in self.model.generate_streaming(
                text=text,
                cfg_value=cfg_value,
                inference_timesteps=inference_timesteps,
            ):
                chunks.append(chunk)
            wav = np.concatenate(chunks)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Streaming generation failed: {type(exc).__name__}: {exc}") from exc

        return self._wav_to_bytes(wav)

    def _wav_to_bytes(self, wav: np.ndarray) -> bytes:
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        wav = np.asarray(wav, dtype=np.float32)

        out = io.BytesIO()
        sf.write(out, wav, self.sample_rate, format="WAV")
        return out.getvalue()

    @staticmethod
    def _require_text(value: Optional[str]) -> str:
        if value is None or not str(value).strip():
            raise HTTPException(status_code=400, detail="'text' field is required.")
        return str(value).strip()

    @staticmethod
    def _to_float(value: Any, *, default: float) -> float:
        if value is None or value == "":
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _to_int(value: Any, *, default: int) -> int:
        if value is None or value == "":
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
