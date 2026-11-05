from __future__ import annotations

import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .edit import Edit
from .io import encode_jpeg, image_stats, load_image, proxy_rgb, save_image
from .pipeline import render
from .presets import load_presets

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"
OUTPUT_DIR = ROOT / "outputs"
PRESET_DIR = ROOT / "presets"


class ExportRequest(BaseModel):
    edit: Edit
    quality: int = Field(95, ge=1, le=100)
    max_size: int | None = Field(None, ge=320)
    output_sharpen: float = Field(0.0, ge=0, le=100)


class Session:
    def __init__(self, path: str | Path, *, long_edge: int = 1600) -> None:
        self.path = Path(path).expanduser().resolve()
        self.loaded = load_image(self.path)
        self.proxy = proxy_rgb(self.loaded, long_edge=long_edge)
        self.proxy_bytes = encode_jpeg(self.proxy, quality=88, dither=False)
        self.info = image_stats(self.loaded.rgb)
        self.presets = load_presets(PRESET_DIR)

    def preview(self, edit: Edit) -> bytes:
        rendered = render(self.proxy, edit)
        return encode_jpeg(rendered, quality=86, dither=False)

    def export(self, request: ExportRequest) -> Path:
        rendered = render(self.loaded.rgb, request.edit)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path = OUTPUT_DIR / f"{self.path.stem}_edit_{stamp}.jpg"
        save_image(
            rendered,
            path,
            quality=request.quality,
            max_size=request.max_size,
            output_sharpen=request.output_sharpen,
            exif=self.loaded.exif,
            icc_profile=self.loaded.icc_profile,
        )
        return path


def create_app(session: Session) -> FastAPI:
    app = FastAPI(title="photolab", docs_url="/api/docs", openapi_url="/api/openapi.json")

    @app.get("/api/session")
    def get_session() -> dict[str, object]:
        return {
            "source": session.path.name,
            "info": session.info,
            "schema": Edit.model_json_schema(),
            "identity": Edit().model_dump(mode="json"),
            "presets": {
                name: preset.model_dump(mode="json") for name, preset in session.presets.items()
            },
            "proxy_url": "/api/proxy",
        }

    @app.get("/api/proxy")
    def get_proxy() -> Response:
        return Response(
            content=session.proxy_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/preview")
    async def post_preview(edit: Edit) -> Response:
        content = await run_in_threadpool(session.preview, edit)
        return Response(
            content=content,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/export")
    async def post_export(request: ExportRequest) -> dict[str, str]:
        path = await run_in_threadpool(session.export, request)
        return {"path": str(path), "url": f"/outputs/{path.name}", "name": path.name}

    @app.get("/outputs/{name}")
    def get_output(name: str) -> FileResponse:
        if "/" in name or "\\" in name or name in {"", ".", ".."}:
            raise HTTPException(status_code=400, detail="invalid file name")
        path = OUTPUT_DIR / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="output not found")
        return FileResponse(path, media_type="image/jpeg", filename=name)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        dist_index = WEB_DIR / "dist" / "index.html"
        if dist_index.is_file():
            return HTMLResponse(dist_index.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<h1>photolab</h1><p>界面尚未构建：请先在 web/ 目录运行 "
            "<code>bun install && bun run build</code>。</p>",
            status_code=503,
        )

    dist_assets = WEB_DIR / "dist" / "assets"
    if dist_assets.is_dir():
        app.mount("/assets", StaticFiles(directory=dist_assets), name="assets")

    return app


def run_server(path: str | Path, *, host: str = "127.0.0.1", port: int = 8000) -> None:
    session = Session(path)
    app = create_app(session)
    uvicorn.run(app, host=host, port=port, log_level="info")
