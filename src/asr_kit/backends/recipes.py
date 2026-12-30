"""Local backend package sets. The core interpreter never imports these packages."""

from dataclasses import dataclass
from typing import Literal

BackendKind = Literal["asr", "diarizer"]


@dataclass(frozen=True)
class BackendRecipe:
    name: str
    python_version: str
    import_name: str
    cuda_packages: tuple[str, ...]
    cpu_packages: tuple[str, ...]
    cuda_index_url: str | None = None
    cpu_index_url: str | None = None
    description: str = ""
    kind: BackendKind = "asr"


_FUNASR_PACKAGES = (
    "torch",
    "torchaudio",
    "funasr>=1.1.0",
    "modelscope>=1.18.0",
    "soundfile",
    "huggingface-hub",
)

_SHERPA_PACKAGES = (
    "sherpa-onnx>=1.10.0",
    "numpy",
    "huggingface-hub",
)

RECIPES = {
    "faster-whisper": BackendRecipe(
        name="faster-whisper",
        python_version="3.11",
        import_name="faster_whisper",
        cuda_packages=("faster-whisper>=1.1.0", "nvidia-cublas-cu12", "nvidia-cudnn-cu12"),
        cpu_packages=("faster-whisper>=1.1.0",),
        description="Whisper inference with CTranslate2.",
    ),
    "funasr": BackendRecipe(
        name="funasr",
        python_version="3.11",
        import_name="funasr",
        cuda_packages=_FUNASR_PACKAGES,
        cpu_packages=_FUNASR_PACKAGES,
        cuda_index_url="https://download.pytorch.org/whl/cu124",
        cpu_index_url="https://download.pytorch.org/whl/cpu",
        description="FunASR models with PyTorch, ModelScope and Hugging Face.",
    ),
    "sherpa-onnx": BackendRecipe(
        name="sherpa-onnx",
        python_version="3.11",
        import_name="sherpa_onnx",
        cuda_packages=_SHERPA_PACKAGES,
        cpu_packages=_SHERPA_PACKAGES,
        description="Offline speaker diarization with sherpa-onnx (ONNX Runtime).",
        kind="diarizer",
    ),
}

ASR_RECIPES = {name: recipe for name, recipe in RECIPES.items() if recipe.kind == "asr"}
