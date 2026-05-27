import io
import os
import re
import tempfile
from pathlib import Path
from typing import Optional, Annotated

import bentoml
from bentoml.validators import ContentType
import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import HTTPException

from dia.model import Dia
from dia.config import DiaConfig
from dia.layers import DiaModel

import dac
import safetensors.torch as st
from huggingface_hub import snapshot_download


MODEL_ID = "cosrigel/dia-finetuning-vnese"

DEFAULT_MODEL_DIR = "/root/models/tts/cosrigel--dia-finetuning-vnese"
DEFAULT_CKPT_PATH = f"{DEFAULT_MODEL_DIR}/model.safetensors"
DEFAULT_CONFIG_PATH = f"{DEFAULT_MODEL_DIR}/config_inference.json"


def setup_environment() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        pass

    token = os.environ.get("HUGGINGFACEHUB_API_TOKEN") or os.environ.get("HF_TOKEN")
    if not token:
        return

    try:
        from huggingface_hub import login  # type: ignore

        login(token=token)
    except Exception:
        pass


def _infer_device() -> torch.device:
    device_env = os.environ.get("DIA_DEVICE")
    if device_env:
        return torch.device(device_env)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_dtype(device: torch.device) -> str:
    dtype_map = {"cpu": "float32", "mps": "float32", "cuda": "float16"}
    return dtype_map.get(device.type, "float16")


def _load_state_dict(ckpt_path: str) -> dict:
    if ckpt_path.endswith(".safetensors"):
        return st.load_file(ckpt_path, device="cpu")
    return torch.load(ckpt_path, map_location="cpu")


def _to_wav_bytes(audio_np: np.ndarray, sr: int = 44100) -> bytes:
    audio_np = np.asarray(audio_np)
    if audio_np.ndim > 1:
        # Ensure mono
        audio_np = audio_np.mean(axis=-1)
    audio_np = audio_np.astype(np.float32, copy=False)
    audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)

    peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
    if peak > 1.0:
        audio_np = audio_np / peak
    audio_np = np.clip(audio_np, -1.0, 1.0)

    out = io.BytesIO()
    sf.write(out, audio_np, int(sr), format="WAV", subtype="PCM_16")
    return out.getvalue()


def _resample_to_44100(in_path: Path) -> Path:
    wav, sr = sf.read(in_path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    if int(sr) == 44100:
        return in_path

    wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    wav_rs = torchaudio.functional.resample(wav_t, int(sr), 44100).squeeze(0).cpu().numpy()

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp_path = Path(tmp.name)
    tmp.close()

    sf.write(tmp_path, wav_rs, 44100, format="WAV")
    return tmp_path


def _trim_silence(audio: np.ndarray, threshold: float = 0.01, margin: int = 1000) -> np.ndarray:
    abs_audio = np.abs(audio)
    idx = np.where(abs_audio > threshold)[0]
    if idx.size == 0:
        return audio
    start = max(int(idx[0]) - int(margin), 0)
    end = min(int(idx[-1]) + int(margin), len(audio))
    return audio[start:end]


@bentoml.service
class DiaVietnameseTTSService:
    def __init__(self):
        setup_environment()
        self.device = _infer_device()
        self.compute_dtype = _compute_dtype(self.device)

        model_dir = os.environ.get("DIA_MODEL_DIR", DEFAULT_MODEL_DIR)
        ckpt_path = os.environ.get("DIA_CKPT_PATH", f"{model_dir}/model.safetensors")
        config_path = os.environ.get("DIA_CONFIG_PATH", f"{model_dir}/config_inference.json")

        ckpt_exists = Path(ckpt_path).exists()
        cfg_exists = Path(config_path).exists()

        if not (ckpt_exists and cfg_exists):
            Path(model_dir).mkdir(parents=True, exist_ok=True)
            print(
                "Local model files missing. Downloading from Hugging Face via snapshot_download... "
                f"(repo={MODEL_ID}, local_dir={model_dir})"
            )
            snapshot_download(
                MODEL_ID,
                local_dir=model_dir,
                repo_type="model",
                local_dir_use_symlinks=False,
            )

        if not Path(ckpt_path).exists():
            raise RuntimeError(f"Checkpoint not found after download: {ckpt_path}")
        if not Path(config_path).exists():
            raise RuntimeError(f"Config not found after download: {config_path}")

        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        cfg = DiaConfig.load(config_path)
        ptmodel = DiaModel(cfg)
        state = _load_state_dict(ckpt_path)
        ptmodel.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state, strict=True)
        ptmodel = ptmodel.to(self.device).eval()

        self.model = Dia(cfg, self.device)
        self.model.model = ptmodel

        self.dac_model = dac.DAC.load(dac.utils.download()).to(self.device)
        self.model.dac_model = self.dac_model

        self.sampling_rate = 44100

    def _waveform_to_binary(self, waveform: np.ndarray) -> bytes:
        audio_np = np.asarray(waveform)
        if audio_np.ndim > 1:
            audio_np = audio_np.mean(axis=-1)
        audio_np = audio_np.astype(np.float32, copy=False)
        audio_np = np.nan_to_num(audio_np, nan=0.0, posinf=0.0, neginf=0.0)

        peak = float(np.max(np.abs(audio_np))) if audio_np.size else 0.0
        if peak > 1.0:
            audio_np = audio_np / peak
        audio_np = np.clip(audio_np, -1.0, 1.0)

        out = io.BytesIO()
        sf.write(out, audio_np, int(self.sampling_rate), format="WAV", subtype="PCM_16")
        return out.getvalue()

    def _generate_impl(
        self,
        *,
        text: str,
        audio_prompt: Optional[Path],
        max_new_tokens: Optional[int],
        cfg_scale: Optional[float],
        temperature: Optional[float],
        top_p: Optional[float],
        cfg_filter_top_k: Optional[int],
        speed_factor: Optional[float],
    ) -> bytes:
        if text is None or not str(text).strip():
            raise HTTPException(status_code=400, detail="'text' is required")

        audio_prompt_path: Optional[Path] = None
        tmp_prompt_path: Optional[Path] = None

        try:
            if audio_prompt is not None:
                if not audio_prompt.exists():
                    raise HTTPException(status_code=400, detail="'audio_prompt' file does not exist")
                audio_prompt_path = _resample_to_44100(audio_prompt)
                if audio_prompt_path != audio_prompt:
                    tmp_prompt_path = audio_prompt_path

            if hasattr(self.model, "reset_conditioning"):
                try:
                    self.model.reset_conditioning()
                except Exception:
                    pass
            elif hasattr(self.model, "voice_encoder_cache"):
                try:
                    self.model.voice_encoder_cache = {}
                except Exception:
                    pass

            text_input = str(text).strip()

            if audio_prompt_path is not None:
                chunks = [text_input]
            else:
                speaker_blocks = re.split(r"(?=\[[^\]]+\])", text_input)
                chunks = []
                current_speaker: Optional[str] = None

                for block in speaker_blocks:
                    block = block.strip()
                    if not block:
                        continue

                    speaker_match = re.match(r"\[([^\]]+)\]\s*(.*)", block, re.DOTALL)
                    if speaker_match:
                        current_speaker = speaker_match.group(1)
                        content = speaker_match.group(2).strip()
                    else:
                        content = block

                    sentences = re.split(r"(?<=[.!?])\s+", content)
                    for sent in sentences:
                        sent = sent.strip()
                        if not sent:
                            continue
                        if current_speaker:
                            chunks.append(f"[{current_speaker}] {sent}")
                        else:
                            chunks.append(sent)

                if not chunks:
                    chunks = [text_input]

            generated_segments: list[np.ndarray] = []
            pause = np.zeros(int(0.25 * self.sampling_rate), dtype=np.float32)

            with torch.inference_mode():
                for chunk in chunks:
                    segment = self.model.generate(
                        chunk,
                        max_tokens=int(max_new_tokens or 3072),
                        cfg_scale=float(cfg_scale or 3.0),
                        temperature=float(temperature or 1.3),
                        top_p=float(top_p or 0.95),
                        use_cfg_filter=True,
                        cfg_filter_top_k=int(cfg_filter_top_k or 35),
                        use_torch_compile=False,
                        audio_prompt_path=str(audio_prompt_path) if audio_prompt_path else None,
                    )
                    if segment is None or not isinstance(segment, np.ndarray):
                        continue
                    seg_np = _trim_silence(segment.astype(np.float32), threshold=0.01, margin=1000)
                    if seg_np.size:
                        generated_segments.append(np.concatenate([seg_np, pause]))

            if not generated_segments:
                raise HTTPException(status_code=500, detail="Model returned no audio")

            audio_np = np.concatenate(generated_segments)

            speed = float(speed_factor or 1.0)
            speed = max(0.1, min(speed, 5.0))
            if speed != 1.0 and audio_np.size > 1:
                original_len = len(audio_np)
                target_len = int(original_len / speed)
                if target_len > 0 and target_len != original_len:
                    x_original = np.arange(original_len)
                    x_resampled = np.linspace(0, original_len - 1, target_len)
                    audio_np = np.interp(x_resampled, x_original, audio_np).astype(np.float32)

            return self._waveform_to_binary(audio_np)

        finally:
            if tmp_prompt_path is not None:
                try:
                    tmp_prompt_path.unlink(missing_ok=True)
                except Exception:
                    pass

    @bentoml.api(route=f"/run/{MODEL_ID}/generate")
    async def generate(
        self,
        text: str,
        max_new_tokens: Optional[int] = 3072,
        cfg_scale: Optional[float] = 3.0,
        temperature: Optional[float] = 1.3,
        top_p: Optional[float] = 0.95,
        cfg_filter_top_k: Optional[int] = 35,
        speed_factor: Optional[float] = 0.94,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        try:
            return self._generate_impl(
                text=text,
                audio_prompt=None,
                max_new_tokens=max_new_tokens,
                cfg_scale=cfg_scale,
                temperature=temperature,
                top_p=top_p,
                cfg_filter_top_k=cfg_filter_top_k,
                speed_factor=speed_factor,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}") from exc

    @bentoml.api(route=f"/run/{MODEL_ID}/generate-with-prompt")
    async def generate_with_prompt(
        self,
        text: str,
        audio_prompt: Path,
        max_new_tokens: Optional[int] = 3072,
        cfg_scale: Optional[float] = 3.0,
        temperature: Optional[float] = 1.3,
        top_p: Optional[float] = 0.95,
        cfg_filter_top_k: Optional[int] = 35,
        speed_factor: Optional[float] = 0.94,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        try:
            return self._generate_impl(
                text=text,
                audio_prompt=audio_prompt,
                max_new_tokens=max_new_tokens,
                cfg_scale=cfg_scale,
                temperature=temperature,
                top_p=top_p,
                cfg_filter_top_k=cfg_filter_top_k,
                speed_factor=speed_factor,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}") from exc
