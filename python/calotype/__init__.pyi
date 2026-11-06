import types
from collections.abc import Sequence
from os import PathLike

import numpy as np
from numpy.typing import NDArray

class Engine:
    def __init__(self) -> None: ...
    def __enter__(self) -> Engine: ...  # noqa: PYI034
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> bool: ...
    def close(self) -> None: ...
    @property
    def adapter_info(self) -> dict[str, str]: ...
    def open(self, path: str | PathLike[str]) -> Photo: ...
    def render(
        self,
        output: Node,
        *,
        long_edge: int | None = None,
    ) -> RenderResult: ...

class BrushStroke:
    def __init__(
        self,
        points: Sequence[tuple[float, float]],
        *,
        radius: float = 0.1,
        hardness: float = 0.5,
        flow: float = 1.0,
        erase: bool = False,
    ) -> None: ...
    @property
    def points(self) -> list[tuple[float, float]]: ...
    @property
    def radius(self) -> float: ...
    @property
    def hardness(self) -> float: ...
    @property
    def flow(self) -> float: ...
    @property
    def erase(self) -> bool: ...

class Graph:
    def __init__(self) -> None: ...
    def synthetic_pattern(self, *, width: int = 1600, height: int = 1000) -> Node: ...
    def source(self, photo: Photo) -> Node: ...
    def exposure(self, image: Node, *, ev: float) -> Node: ...
    def white_balance(
        self,
        image: Node,
        *,
        temperature: float = 6500.0,
        tint: float = 0.0,
    ) -> Node: ...
    def saturation(self, image: Node, *, amount: float = 1.0) -> Node: ...
    def contrast(self, image: Node, *, amount: float = 0.0) -> Node: ...
    def log_tone_curve(self, image: Node, *, points: Sequence[tuple[float, float]]) -> Node: ...
    def black_white_point(
        self, image: Node, *, black_point: float = 0.0, white_point: float = 1.0
    ) -> Node: ...
    def three_way_grade(
        self,
        image: Node,
        *,
        shadows_hue: float = 0.0,
        shadows_strength: float = 0.0,
        midtones_hue: float = 0.0,
        midtones_strength: float = 0.0,
        highlights_hue: float = 0.0,
        highlights_strength: float = 0.0,
    ) -> Node: ...
    def luminance_range_mask(
        self,
        image: Node,
        *,
        low_ev: float = -4.0,
        high_ev: float = 2.0,
        feather_ev: float = 0.5,
    ) -> Mask: ...
    def linear_gradient_mask(
        self,
        image: Node,
        *,
        start_x: float = 0.5,
        start_y: float = 0.0,
        end_x: float = 0.5,
        end_y: float = 1.0,
    ) -> Mask: ...
    def radial_mask(
        self,
        image: Node,
        *,
        center_x: float = 0.5,
        center_y: float = 0.5,
        radius_x: float = 0.25,
        radius_y: float = 0.25,
        feather: float = 0.5,
    ) -> Mask: ...
    def color_range_mask(
        self,
        image: Node,
        *,
        hue: float,
        hue_range: float = 60.0,
        hue_feather: float = 10.0,
        low_ev: float = -4.0,
        high_ev: float = 2.0,
        feather_ev: float = 0.5,
        chroma_min: float = 0.01,
        chroma_max: float = 0.4,
        chroma_feather: float = 0.02,
    ) -> Mask: ...
    def brush_mask(self, image: Node, *, strokes: Sequence[BrushStroke]) -> Mask: ...
    def invert_mask(self, mask: Mask) -> Mask: ...
    def combine_masks(
        self,
        left: Mask,
        right: Mask,
        *,
        operation: str = "multiply",
    ) -> Mask: ...
    def blend(self, base: Node, adjusted: Node, mask: Mask) -> Node: ...
    def selective_color(
        self,
        image: Node,
        *,
        hue: float,
        hue_range: float = 60.0,
        feather: float = 10.0,
        hue_shift: float = 0.0,
        saturation_shift: float = 0.0,
        lightness_shift: float = 0.0,
    ) -> Node: ...
    def output(self, image: Node, *, color_space: str = "srgb") -> Node: ...

class Photo:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def format(self) -> str: ...
    @property
    def decoder(self) -> str: ...
    @property
    def camera_make(self) -> str: ...
    @property
    def camera_model(self) -> str: ...
    @property
    def lens_model(self) -> str | None: ...
    @property
    def orientation(self) -> int | None: ...
    @property
    def metadata(self) -> dict[str, str]: ...

class Node: ...
class Mask: ...

class RenderResult:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def color_space(self) -> str: ...
    @property
    def render_time_ms(self) -> float: ...
    @property
    def stats(self) -> Statistics: ...
    def to_numpy(self, *, max_edge: int = 1024) -> NDArray[np.uint8]: ...
    def save(self, path: str | PathLike[str], *, quality: int = 90) -> None: ...

class Statistics:
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def color_space(self) -> str: ...
    @property
    def channel_min(self) -> tuple[int, int, int]: ...
    @property
    def channel_max(self) -> tuple[int, int, int]: ...
    @property
    def mean_luminance(self) -> float: ...
    @property
    def low_clipping_percent(self) -> float: ...
    @property
    def high_clipping_percent(self) -> float: ...
