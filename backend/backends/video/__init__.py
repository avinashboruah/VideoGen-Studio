"""Video backend protocol and factory."""

import threading
from collections.abc import Callable
from typing import Optional, Protocol

from .. import ModelConfig


class VideoBackend(Protocol):
    MODEL_CONFIGS: list[ModelConfig]

    async def load_model(self, model_size: str) -> None: ...
    async def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        num_frames: int = 24,
        fps: int = 8,
        guidance_scale: float = 7.0,
        num_inference_steps: int = 50,
        seed: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> tuple[str, float]: ...
    async def generate_from_image(
        self, image_path: str, prompt: str, num_frames: int = 24,
        seed: int | None = None,
    ) -> tuple[str, float]: ...
    def unload_model(self) -> None: ...
    def is_loaded(self) -> bool: ...


_VIDEO_ENGINE_ALIASES = {
    "cogvideo": "cogvideo",
    "cogvideo-5b": "cogvideo",
    "cogvideo-5b-i2v": "cogvideo",
    "cogvideo-2b": "cogvideo-2b",
    "cogvideo-2b-t2v": "cogvideo-2b",
    "wan-t2v": "wan-t2v",
    "wan-t2v-1.3b": "wan-t2v",
    "wan-i2v": "wan-i2v",
    "wan-i2v-14b": "wan-i2v",
    "ltx": "ltx",
    "ltx-video": "ltx",
    "hunyuan": "hunyuan",
    "hunyuan-video": "hunyuan",
    "mochi": "mochi",
    "mochi-1-preview": "mochi",
    "svd": "svd",
    "svd-xt": "svd",
}

_video_backends: dict[str, "VideoBackend"] = {}
_video_backends_lock = threading.Lock()


def get_video_backend(engine: str) -> VideoBackend:
    """Get or create a video backend for the given engine or model name."""
    canonical = _VIDEO_ENGINE_ALIASES.get(engine)
    if canonical is None:
        raise ValueError(f"Unknown video engine: {engine}")

    if canonical in _video_backends:
        return _video_backends[canonical]

    with _video_backends_lock:
        if canonical in _video_backends:
            return _video_backends[canonical]

        if canonical in ("cogvideo", "cogvideo-2b"):
            from .cogvideo_backend import CogVideoBackend
            backend = CogVideoBackend()
        elif canonical in ("wan-t2v", "wan-i2v"):
            from .wan_backend import WanBackend
            backend = WanBackend()
        elif canonical == "ltx":
            from .ltx_backend import LTXVideoBackend
            backend = LTXVideoBackend()
        elif canonical == "hunyuan":
            from .hunyuan_backend import HunyuanVideoBackend
            backend = HunyuanVideoBackend()
        elif canonical == "mochi":
            from .mochi_backend import MochiBackend
            backend = MochiBackend()
        elif canonical == "svd":
            from .svd_backend import StableVideoDiffusionBackend
            backend = StableVideoDiffusionBackend()
        else:
            raise ValueError(f"Unknown video engine: {engine}")

        _video_backends[canonical] = backend
        return backend


def reset_video_backends():
    """Reset video backend instances (useful for testing)."""
    _video_backends.clear()
