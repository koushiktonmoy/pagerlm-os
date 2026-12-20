"""Lightweight FastAPI + WebSocket Localhost OS Inspector Server (FR-9)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pagerlm.inference.engine import PagerLMEngine


STATIC_DIR = Path(__file__).parent / "static"


class SubmitPromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    system_prompt: str = "You are a concise Operating Systems assistant."
    max_new_tokens: int = Field(default=48, ge=1, le=512)
    priority: int = Field(default=1, ge=1, le=10)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    use_chat_template: bool = True


class UpdatePolicyRequest(BaseModel):
    replacement_policy: Optional[str] = None
    layer_pool_frames: Optional[int] = Field(default=None, ge=1, le=64)
    pin_embedding_page: Optional[bool] = None
    step_delay_ms: Optional[int] = Field(default=None, ge=0, le=1000)


def create_app(engine: PagerLMEngine, start_worker: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            engine.start_background_worker()
        try:
            yield
        finally:
            engine.stop_background_worker()

    app = FastAPI(
        title="PagerLM-OS Live Kernel Inspector",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.engine = engine

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/state")
    async def get_state():
        return engine.snapshot_state()

    @app.get("/api/vfs-manifest")
    async def get_manifest():
        return engine.manifest.to_dict()

    @app.post("/api/submit")
    async def submit_prompt(req: SubmitPromptRequest):
        try:
            pcb = engine.submit_prompt(
                prompt=req.prompt,
                system_prompt=req.system_prompt,
                max_new_tokens=req.max_new_tokens,
                priority=req.priority,
                temperature=req.temperature,
                use_chat_template=req.use_chat_template,
            )
            return {"ok": True, "pcb": pcb.to_summary_dict()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/policy")
    async def update_policy(req: UpdatePolicyRequest):
        updated = engine.update_runtime_policy(
            replacement_policy=req.replacement_policy,
            layer_pool_frames=req.layer_pool_frames,
            pin_embedding_page=req.pin_embedding_page,
            step_delay_ms=req.step_delay_ms,
        )
        return {"ok": True, "config": updated, "frames": engine.frame_pool.snapshot_frames()}

    @app.post("/api/abort/{pid}")
    async def abort_pid(pid: int):
        ok = engine.abort_process(pid)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Active PID {pid} not found")
        return {"ok": True, "pid": pid}

    @app.websocket("/ws/events")
    async def websocket_events(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        q = engine.event_bus.subscribe(loop)
        try:
            await ws.send_json({"type": "INITIAL_STATE", "data": engine.snapshot_state()})
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=0.5)
                    await ws.send_json(msg)
                except asyncio.TimeoutError:
                    # Periodic lightweight heartbeat + RSS sample
                    await ws.send_json(
                        {
                            "type": "HEARTBEAT",
                            "data": {
                                "metrics": engine.telemetry.snapshot_metrics(
                                    list(engine._pcbs.values())
                                ),
                                "frames": engine.frame_pool.snapshot_frames(),
                            },
                        }
                    )
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            engine.event_bus.unsubscribe(loop, q)

    return app
