from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console

from .edit import Edit
from .io import image_stats, load_image, make_before_after, resize_linear, save_image
from .pipeline import render
from .presets import load_preset

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="本地、确定性的 Lightroom 风格照片调色引擎。",
)
console = Console()


def _resolve_output(output: Path, stem: str, suffix: str = ".jpg") -> Path:
    if output.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return output
    output.mkdir(parents=True, exist_ok=True)
    return output / f"{stem}{suffix}"


def _load_edit(preset: Path | None) -> Edit:
    return load_preset(preset) if preset is not None else Edit()


@app.command()
def info(image: Path = typer.Argument(..., exists=True, help="输入图片")) -> None:
    """输出尺寸、直方图、白平衡、饱和度和细节统计。"""
    loaded = load_image(image)
    stats = image_stats(loaded.rgb)
    stats["file"] = str(loaded.source)
    console.print_json(json.dumps(stats, ensure_ascii=False))


@app.command()
def apply(
    image: Path = typer.Argument(..., exists=True, help="输入图片"),
    preset: Path | None = typer.Option(None, "--preset", "-p", help="JSON 预设"),
    output: Path = typer.Option(Path("outputs"), "--output", "-o", help="输出文件或目录"),
    quality: int = typer.Option(95, "--quality", "-q", min=1, max=100),
    max_size: int | None = typer.Option(None, "--max-size", help="长边像素上限"),
    output_sharpen: float = typer.Option(0.0, "--output-sharpen", help="输出锐化强度 0-100"),
) -> None:
    """按预设渲染全分辨率图片。"""
    edit = _load_edit(preset)
    started = time.perf_counter()
    loaded = load_image(image)
    rendered = render(loaded.rgb, edit)
    path = _resolve_output(output, f"{loaded.source.stem}_edit")
    save_image(
        rendered,
        path,
        quality=quality,
        max_size=max_size,
        output_sharpen=output_sharpen,
        exif=loaded.exif,
        icc_profile=loaded.icc_profile,
    )
    elapsed = time.perf_counter() - started
    console.print(f"[green]已输出[/green] {path}  [dim]{elapsed:.2f}s[/dim]")


@app.command()
def preview(
    image: Path = typer.Argument(..., exists=True, help="输入图片"),
    preset: Path | None = typer.Option(None, "--preset", "-p", help="JSON 预设"),
    output: Path = typer.Option(Path("previews"), "--output", "-o", help="输出文件或目录"),
    size: int = typer.Option(1600, "--size", min=320, help="预览长边"),
    quality: int = typer.Option(88, "--quality", "-q", min=1, max=100),
) -> None:
    """在缩略图上快速渲染，用于调参。"""
    edit = _load_edit(preset)
    started = time.perf_counter()
    loaded = load_image(image)
    proxy = resize_linear(loaded.rgb, size)
    rendered = render(proxy, edit)
    path = _resolve_output(output, f"{loaded.source.stem}_preview")
    save_image(rendered, path, quality=quality, exif=loaded.exif, icc_profile=loaded.icc_profile)
    elapsed = time.perf_counter() - started
    console.print(f"[green]已输出[/green] {path}  [dim]{elapsed:.2f}s[/dim]")


@app.command()
def compare(
    before: Path = typer.Argument(..., exists=True, help="原始图片"),
    after: Path = typer.Argument(..., exists=True, help="处理后图片"),
    output: Path = typer.Option(Path("outputs"), "--output", "-o", help="输出文件或目录"),
    size: int = typer.Option(1800, "--size", min=320, help="单边最长像素"),
) -> None:
    """生成左右并排的前后对比图。"""
    before_loaded = load_image(before)
    after_loaded = load_image(after)
    path = _resolve_output(output, f"{before_loaded.source.stem}_before_after")
    make_before_after(before_loaded, after_loaded.rgb, path, long_edge=size)
    console.print(f"[green]已输出[/green] {path}")


@app.command()
def schema() -> None:
    """输出 Edit 的 JSON Schema，供 UI 或外部工具使用。"""
    typer.echo(json.dumps(Edit.model_json_schema(), ensure_ascii=False, indent=2))


@app.command()
def ui(
    image: Path = typer.Argument(..., exists=True, help="要编辑的图片"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """启动本地滑块界面。"""
    from .server import run_server

    console.print(f"[green]本地界面[/green] http://{host}:{port}")
    run_server(image, host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
