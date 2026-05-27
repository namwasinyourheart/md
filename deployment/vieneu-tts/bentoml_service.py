import io
import os
import tempfile
from pathlib import Path
from typing import Annotated, Optional

import bentoml
from bentoml.validators import ContentType

try:
    import numpy as np  # type: ignore
    import soundfile as sf  # type: ignore
except Exception:  # pragma: no cover
    np = None  # type: ignore
    sf = None  # type: ignore

try:
    from vieneu import Vieneu
except Exception as e:  # pragma: no cover
    raise RuntimeError("vieneu must be installed: pip install -U vieneu") from e


def _read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _audio_spec_to_waveform(audio_spec: object) -> Optional[tuple["np.ndarray", int]]:
    if np is None:
        return None

    sr = None
    wav = None

    if isinstance(audio_spec, tuple) and len(audio_spec) == 2:
        wav, sr = audio_spec
    elif isinstance(audio_spec, dict):
        wav = audio_spec.get("audio") or audio_spec.get("wav")
        sr = audio_spec.get("sampling_rate") or audio_spec.get("sr")
    else:
        for wav_key in ("audio", "wav"):
            if hasattr(audio_spec, wav_key):
                wav = getattr(audio_spec, wav_key)
                break
        for sr_key in ("sampling_rate", "sr"):
            if hasattr(audio_spec, sr_key):
                sr = getattr(audio_spec, sr_key)
                break

    if wav is None:
        return None

    try:
        wav_np = np.asarray(wav, dtype=np.float32)
    except Exception:
        return None

    if sr is None:
        sr_i = 24000
    else:
        try:
            sr_i = int(sr)
        except Exception:
            sr_i = 24000

    return wav_np, sr_i


def _waveform_to_binary(waveform: "np.ndarray", sampling_rate: int) -> bytes:
    if sf is None:
        raise RuntimeError("soundfile must be installed to return WAV binary")
    out = io.BytesIO()
    sf.write(out, waveform, int(sampling_rate), format="WAV")
    return out.getvalue()


@bentoml.service
class VieneuTTSService:
    def __init__(self):
        self.tts = Vieneu()

        try:
            self._voices = self.tts.list_preset_voices()
        except Exception:
            self._voices = []

    @bentoml.api(route="/voices")
    async def voices(self) -> list[tuple[str, str]]:
        return list(self._voices)

    @bentoml.api(route="/synthesize")
    async def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        voice_data = None
        if voice_id:
            voice_data = self.tts.get_preset_voice(voice_id)

        audio_spec = self.tts.infer(text=text, voice=voice_data) if voice_data else self.tts.infer(text=text)

        parsed = _audio_spec_to_waveform(audio_spec)
        if parsed is not None and sf is not None:
            wav_np, sr_i = parsed
            return _waveform_to_binary(wav_np, sr_i)

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            self.tts.save(audio_spec, tmp_path)
            return _read_file_bytes(tmp_path)
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @bentoml.api(route="/clone")
    async def clone(
        self,
        text: str,
        ref_audio: Path,
        ref_text: str,
    ) -> Annotated[bytes, ContentType("audio/wav")]:
        audio_spec = self.tts.infer(
            text=text,
            ref_audio=str(ref_audio),
            ref_text=ref_text,
        )

        parsed = _audio_spec_to_waveform(audio_spec)
        if parsed is not None and sf is not None:
            wav_np, sr_i = parsed
            return _waveform_to_binary(wav_np, sr_i)

        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                tmp_path = f.name
            self.tts.save(audio_spec, tmp_path)
            return _read_file_bytes(tmp_path)
        finally:
            if tmp_path:
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    def __del__(self):
        try:
            self.tts.close()
        except Exception:
            pass
