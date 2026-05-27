import io
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union, Annotated

import bentoml
from bentoml.validators import ContentType
import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import HTTPException
from omnivoice import OmniVoice, OmniVoiceGenerationConfig


MODEL_ID = os.environ.get("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
DEFAULT_DESIGN_INSTRUCT = "Female, Young Adult, Moderate Pitch, American Accent"




@bentoml.service
class OmniVoiceService:

    def __init__(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model from {MODEL_ID} to {device} ...")
        self.model = OmniVoice.from_pretrained(
            MODEL_ID,
            device_map=device,
            dtype=torch.float16 if device == "cuda" else torch.float32,
            load_asr=True,
        )
        self.sampling_rate = self.model.sampling_rate
        print("Model loaded successfully!")

    @bentoml.api(route="/run/k2-fsa/OmniVoice/clone")
    async def clone(
        self,
        text: str,
        ref_audio: Path,
        language: Optional[str] = None,
        ref_text: Optional[str] = None,
        num_step: Optional[int] = 32,
        guidance_scale: Optional[float] = 2.0,
        t_shift: Optional[float] = 0.1,
        denoise: Optional[bool] = True,
        position_temperature: Optional[float] = 5.0,
        class_temperature: Optional[float] = 0.0,
        layer_penalty_factor: Optional[float] = 5.0,
        preprocess_prompt: Optional[bool] = True,
        postprocess_output: Optional[bool] = True,
        speed: Optional[float] = 1.0,
        duration: Optional[float] = None,
        audio_chunk_duration: Optional[float] = 15.0,
        audio_chunk_threshold: Optional[float] = 30.0,
    ) -> Annotated[Path, ContentType("audio/wav")]:
        text = self._require_text(text)
        language = self._normalize_language(language)
        ref_text = self._empty_to_none(ref_text)

        num_step = self._to_int(num_step, default=32)
        guidance_scale = self._to_float(guidance_scale, default=2.0)
        t_shift = self._to_float(t_shift, default=0.1)
        denoise = self._to_bool(denoise, default=True)
        position_temperature = self._to_float(position_temperature, default=5.0)
        class_temperature = self._to_float(class_temperature, default=0.0)
        layer_penalty_factor = self._to_float(layer_penalty_factor, default=5.0)
        preprocess_prompt = self._to_bool(preprocess_prompt, default=True)
        postprocess_output = self._to_bool(postprocess_output, default=True)
        speed = self._to_optional_float(speed)
        duration = self._to_optional_float(duration)
        audio_chunk_duration = self._to_float(audio_chunk_duration, default=15.0)
        audio_chunk_threshold = self._to_float(audio_chunk_threshold, default=30.0)

        ref_audio_tuple = self._decode_audio(ref_audio)

        generation_config = OmniVoiceGenerationConfig(
            num_step=num_step,
            guidance_scale=guidance_scale,
            denoise=denoise,
            preprocess_prompt=preprocess_prompt,
            postprocess_output=postprocess_output,
        )

        kwargs = self._build_generation_kwargs(
            text=text,
            language=language,
            generation_config=generation_config,
            speed=speed,
            duration=duration,
        )

        kwargs["t_shift"] = t_shift
        kwargs["position_temperature"] = position_temperature
        kwargs["class_temperature"] = class_temperature
        kwargs["layer_penalty_factor"] = layer_penalty_factor
        kwargs["audio_chunk_duration"] = audio_chunk_duration
        kwargs["audio_chunk_threshold"] = audio_chunk_threshold

        kwargs["voice_clone_prompt"] = self.model.create_voice_clone_prompt(
            ref_audio=ref_audio_tuple,
            ref_text=ref_text,
        )

        waveform = self._generate_audio(**kwargs)
        return self._waveform_to_binary(waveform)

    @bentoml.api(route="/run/k2-fsa/OmniVoice/design")
    async def design(
        self,
        text: str,
        language: Optional[str] = None,
        instruct: Optional[str] = DEFAULT_DESIGN_INSTRUCT,
        num_step: Optional[int] = 32,
        guidance_scale: Optional[float] = 2.0,
        t_shift: Optional[float] = 0.1,
        denoise: Optional[bool] = True,
        position_temperature: Optional[float] = 5.0,
        class_temperature: Optional[float] = 0.0,
        layer_penalty_factor: Optional[float] = 5.0,
        preprocess_prompt: Optional[bool] = True,
        postprocess_output: Optional[bool] = True,
        speed: Optional[float] = 1.0,
        duration: Optional[float] = None,
        audio_chunk_duration: Optional[float] = 15.0,
        audio_chunk_threshold: Optional[float] = 30.0,
    ) -> Annotated[Path, ContentType("audio/wav")]:
        text = self._require_text(text)
        language = self._normalize_language(language)
        instruct = self._empty_to_none(instruct) or DEFAULT_DESIGN_INSTRUCT

        num_step = self._to_int(num_step, default=32)
        guidance_scale = self._to_float(guidance_scale, default=2.0)
        t_shift = self._to_float(t_shift, default=0.1)
        denoise = self._to_bool(denoise, default=True)
        position_temperature = self._to_float(position_temperature, default=5.0)
        class_temperature = self._to_float(class_temperature, default=0.0)
        layer_penalty_factor = self._to_float(layer_penalty_factor, default=5.0)
        preprocess_prompt = self._to_bool(preprocess_prompt, default=True)
        postprocess_output = self._to_bool(postprocess_output, default=True)
        speed = self._to_optional_float(speed)
        duration = self._to_optional_float(duration)
        audio_chunk_duration = self._to_float(audio_chunk_duration, default=15.0)
        audio_chunk_threshold = self._to_float(audio_chunk_threshold, default=30.0)

        generation_config = OmniVoiceGenerationConfig(
            num_step=num_step,
            guidance_scale=guidance_scale,
            denoise=denoise,
            preprocess_prompt=preprocess_prompt,
            postprocess_output=postprocess_output,
        )

        kwargs = self._build_generation_kwargs(
            text=text,
            language=language,
            generation_config=generation_config,
            speed=speed,
            duration=duration,
        )

        kwargs["t_shift"] = t_shift
        kwargs["position_temperature"] = position_temperature
        kwargs["class_temperature"] = class_temperature
        kwargs["layer_penalty_factor"] = layer_penalty_factor
        kwargs["audio_chunk_duration"] = audio_chunk_duration
        kwargs["audio_chunk_threshold"] = audio_chunk_threshold

        if instruct is not None:
            kwargs["instruct"] = instruct

        waveform = self._generate_audio(**kwargs)
        return self._waveform_to_binary(waveform)

    def _generate_audio(self, **kwargs: Any) -> torch.Tensor:
        try:
            audio_segments = self.model.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Generation failed: {type(exc).__name__}: {exc}") from exc

        if not audio_segments:
            raise HTTPException(status_code=500, detail="Model returned no audio output.")

        first_segment = audio_segments[0]
        if isinstance(first_segment, torch.Tensor):
            tensor = first_segment.detach().cpu()
        elif isinstance(first_segment, np.ndarray):
            tensor = torch.from_numpy(first_segment).detach().cpu()
        else:
            raise HTTPException(
                status_code=500,
                detail=f"Unsupported audio segment type: {type(first_segment).__name__}",
            )

        waveform = tensor.squeeze(0)
        if not waveform.is_floating_point():
            waveform = waveform.float()
        return waveform

    def _waveform_to_binary(self, waveform: torch.Tensor) -> bytes:
        output_io = io.BytesIO()
        audio = waveform.detach().cpu()
        if audio.ndim != 1:
            audio = audio.squeeze()
        audio_np = audio.to(dtype=torch.float32).numpy()
        sf.write(output_io, audio_np, self.sampling_rate, format="WAV")
        return output_io.getvalue()

    def _build_generation_kwargs(
        self,
        *,
        text: str,
        language: Optional[str],
        generation_config: OmniVoiceGenerationConfig,
        speed: Optional[float],
        duration: Optional[float],
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "text": text.strip(),
            "language": language,
            "generation_config": generation_config,
        }
        if speed is not None and speed > 0:
            kwargs["speed"] = speed
        if duration is not None and duration > 0:
            kwargs["duration"] = duration
        return kwargs

    def _decode_audio(self, source: Union[Path, str, bytes]) -> tuple[torch.Tensor, int]:
        if isinstance(source, (Path, str)):
            path = Path(source)
            if not path.exists():
                raise HTTPException(status_code=400, detail="'ref_audio' file does not exist.")
            try:
                audio_data, sample_rate = sf.read(path, dtype="float32")
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}") from exc
        else:
            if not source:
                raise HTTPException(status_code=400, detail="Empty audio file.")
            try:
                audio_data, sample_rate = sf.read(io.BytesIO(source), dtype="float32")
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=f"Failed to decode audio: {exc}") from exc

        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)
        waveform = torch.from_numpy(audio_data).float()
        return waveform, sample_rate

    @staticmethod
    def _require_text(value: Optional[str]) -> str:
        if value is None or not str(value).strip():
            raise HTTPException(status_code=400, detail="'text' field is required.")
        return str(value)

    @staticmethod
    def _normalize_language(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value_str = str(value).strip()
        if not value_str or value_str.lower() == "auto":
            return None
        return value_str

    @staticmethod
    def _empty_to_none(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value_str = str(value).strip()
        return value_str if value_str else None

    @staticmethod
    def _to_bool(value: Any, *, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        value_str = str(value).strip().lower()
        if value_str in {"true", "1", "yes", "on"}:
            return True
        if value_str in {"false", "0", "no", "off"}:
            return False
        return default

    @staticmethod
    def _to_float(value: Any, *, default: float) -> float:
        if value is None or value == "":
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _to_optional_float(value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _to_int(value: Any, *, default: int) -> int:
        if value is None or value == "":
            return default
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
