"""Pause, resume and stop an active test grid using Forge’s API."""

from threading import Condition
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel

from modules import progress, script_callbacks, shared
from modules.sd_samplers_common import InterruptedException

ROUTE = "/sdapi/v1/test-grid-control"
condition = Condition()
controlled_task = None
requested = "running"
paused = False


class ControlRequest(BaseModel):
    task_id: str
    action: Literal["pause", "resume", "stop", "status"]


def control(request: ControlRequest):
    global controlled_task, requested, paused
    with condition:
        if not request.task_id.startswith("task(test-grid-") or request.task_id != progress.current_task:
            raise HTTPException(409, "This grid is no longer the active Forge task.")
        if controlled_task != request.task_id:
            controlled_task = request.task_id
            requested = "running"
            paused = False
        if request.action != "status" and requested != "stopping":
            requested = {"pause": "pausing", "resume": "running", "stop": "stopping"}[request.action]
            condition.notify_all()
        phase = "paused" if paused and requested == "pausing" else requested
        return {"phase": phase}


def wait_at_denoiser(_params):
    global paused
    if controlled_task is None or progress.current_task != controlled_task:
        return
    with condition:
        if progress.current_task != controlled_task:
            return
        paused = requested == "pausing"
        try:
            while requested == "pausing" and not (shared.state.interrupted or shared.state.skipped):
                if progress.current_task != controlled_task or shared.state.stopping_generation:
                    return
                # Forge's own browser Interrupt and Skip do not notify this condition.
                condition.wait(timeout=0.25)
            if requested == "stopping":
                shared.state.interrupt()
            if shared.state.interrupted or shared.state.skipped:
                raise InterruptedException
        finally:
            paused = False


def register_routes(_demo, app):
    if any(getattr(route, "path", None) == ROUTE for route in app.routes):
        return
    for route in app.routes:
        if getattr(route, "path", None) == "/sdapi/v1/txt2img":
            # Register through the same API instance to inherit its authentication.
            api = route.endpoint.__self__
            api.add_api_route(ROUTE, lambda: {"available": True}, methods=["GET"])
            api.add_api_route(ROUTE, control, methods=["POST"])
            return


script_callbacks.on_cfg_denoiser(wait_at_denoiser)
script_callbacks.on_app_started(register_routes)
