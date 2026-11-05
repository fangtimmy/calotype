from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WhiteBalance(FrozenModel):
    temperature: float = Field(
        0.0,
        ge=-100,
        le=100,
        title="色温",
        description="相对色温偏移，正值偏暖，负值偏冷。",
    )
    tint: float = Field(
        0.0,
        ge=-100,
        le=100,
        title="色调",
        description="绿-品红偏移，正值偏品红。",
    )


class BasicTone(FrozenModel):
    exposure: float = Field(0.0, ge=-5, le=5, title="曝光", description="以 EV 为单位，正值提亮。")
    brightness: float = Field(0.0, ge=-100, le=100, title="亮度", description="主要影响中间调。")
    contrast: float = Field(0.0, ge=-100, le=100, title="对比度")
    highlights: float = Field(0.0, ge=-100, le=100, title="高光")
    shadows: float = Field(0.0, ge=-100, le=100, title="阴影")
    whites: float = Field(0.0, ge=-100, le=100, title="白色色阶")
    blacks: float = Field(0.0, ge=-100, le=100, title="黑色色阶")


class Presence(FrozenModel):
    texture: float = Field(0.0, ge=-100, le=100, title="纹理")
    clarity: float = Field(0.0, ge=-100, le=100, title="清晰度")
    dehaze: float = Field(0.0, ge=-100, le=100, title="去雾")
    vibrance: float = Field(0.0, ge=-100, le=100, title="鲜艳度")
    saturation: float = Field(0.0, ge=-100, le=100, title="饱和度")
    brilliance: float = Field(
        0.0,
        ge=-100,
        le=100,
        title="亮丽",
        description="iPhone 风格复合参数：中间调对比与自然饱和度。",
    )


class ParametricCurve(FrozenModel):
    shadows: float = Field(0.0, ge=-100, le=100, title="阴影")
    darks: float = Field(0.0, ge=-100, le=100, title="暗部")
    lights: float = Field(0.0, ge=-100, le=100, title="亮部")
    highlights: float = Field(0.0, ge=-100, le=100, title="高光")


class ToneCurve(FrozenModel):
    parametric: ParametricCurve = Field(default_factory=ParametricCurve)
    points: Annotated[
        tuple[tuple[float, float], ...],
        Field(
            title="点曲线",
            description="归一化 (x, y) 控制点，x 必须严格递增。",
        ),
    ] = ((0.0, 0.0), (1.0, 1.0))

    @field_validator("points")
    @classmethod
    def validate_points(
        cls, value: tuple[tuple[float, float], ...]
    ) -> tuple[tuple[float, float], ...]:
        if len(value) < 2:
            raise ValueError("点曲线至少需要两个控制点")
        xs = [point[0] for point in value]
        ys = [point[1] for point in value]
        if any(x < 0 or x > 1 for x in xs) or any(y < 0 or y > 1 for y in ys):
            raise ValueError("点曲线坐标必须位于 0..1")
        if any(b <= a for a, b in zip(xs, xs[1:], strict=False)):
            raise ValueError("点曲线 x 必须严格递增")
        return value


class HSLBand(FrozenModel):
    hue: float = Field(0.0, ge=-100, le=100, title="色相")
    saturation: float = Field(0.0, ge=-100, le=100, title="饱和度")
    luminance: float = Field(0.0, ge=-100, le=100, title="明度")


class ColorMixer(FrozenModel):
    red: HSLBand = Field(default_factory=HSLBand, title="红色")
    orange: HSLBand = Field(default_factory=HSLBand, title="橙色")
    yellow: HSLBand = Field(default_factory=HSLBand, title="黄色")
    green: HSLBand = Field(default_factory=HSLBand, title="绿色")
    aqua: HSLBand = Field(default_factory=HSLBand, title="青色")
    blue: HSLBand = Field(default_factory=HSLBand, title="蓝色")
    purple: HSLBand = Field(default_factory=HSLBand, title="紫色")
    magenta: HSLBand = Field(default_factory=HSLBand, title="洋红")


class GradingZone(FrozenModel):
    hue: float = Field(0.0, ge=0, le=360, title="色相")
    saturation: float = Field(0.0, ge=0, le=100, title="饱和度")
    luminance: float = Field(0.0, ge=-100, le=100, title="明度")


class ColorGrading(FrozenModel):
    shadows: GradingZone = Field(default_factory=GradingZone, title="阴影")
    midtones: GradingZone = Field(default_factory=GradingZone, title="中间调")
    highlights: GradingZone = Field(default_factory=GradingZone, title="高光")
    blending: float = Field(50.0, ge=0, le=100, title="混合")
    balance: float = Field(0.0, ge=-100, le=100, title="平衡")


class Detail(FrozenModel):
    sharpen_amount: float = Field(0.0, ge=0, le=150, title="锐化数量")
    sharpen_radius: float = Field(0.9, ge=0.1, le=3.0, title="锐化半径")
    sharpen_detail: float = Field(25.0, ge=0, le=100, title="锐化细节")
    sharpen_masking: float = Field(0.0, ge=0, le=100, title="锐化蒙版")
    nr_luminance: float = Field(0.0, ge=0, le=100, title="明度降噪")
    nr_chroma: float = Field(0.0, ge=0, le=100, title="色彩降噪")


class Effects(FrozenModel):
    vignette_amount: float = Field(0.0, ge=-100, le=100, title="暗角数量")
    vignette_midpoint: float = Field(50.0, ge=0, le=100, title="暗角中点")
    vignette_feather: float = Field(50.0, ge=0, le=100, title="暗角羽化")
    vignette_highlights: float = Field(0.0, ge=0, le=100, title="高光保护")
    grain_amount: float = Field(0.0, ge=0, le=100, title="颗粒数量")
    grain_size: float = Field(25.0, ge=0, le=100, title="颗粒大小")
    grain_roughness: float = Field(50.0, ge=0, le=100, title="颗粒粗糙度")


class Geometry(FrozenModel):
    crop: tuple[float, float, float, float] | None = Field(
        None,
        title="裁剪",
        description="归一化 (left, top, right, bottom)，None 表示不裁剪。",
    )
    angle: float = Field(0.0, ge=-45, le=45, title="校正角度")
    flip_horizontal: bool = Field(False, title="水平翻转")
    flip_vertical: bool = Field(False, title="垂直翻转")

    @field_validator("crop")
    @classmethod
    def validate_crop(
        cls, value: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        if value is None:
            return None
        left, top, right, bottom = value
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("裁剪坐标必须满足 0 <= left < right <= 1 且 0 <= top < bottom <= 1")
        return value


class Edit(FrozenModel):
    white_balance: WhiteBalance = Field(default_factory=WhiteBalance)
    basic: BasicTone = Field(default_factory=BasicTone)
    presence: Presence = Field(default_factory=Presence)
    tone_curve: ToneCurve = Field(default_factory=ToneCurve)
    color_mixer: ColorMixer = Field(default_factory=ColorMixer)
    color_grading: ColorGrading = Field(default_factory=ColorGrading)
    detail: Detail = Field(default_factory=Detail)
    effects: Effects = Field(default_factory=Effects)
    geometry: Geometry = Field(default_factory=Geometry)

    def is_identity(self) -> bool:
        return self == Edit()
