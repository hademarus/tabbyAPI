"""Tier 2 diagnostics HTTP routes (`/v1/diagnostics/*`)."""

from __future__ import annotations

from typing import Any, List, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from common import model
from common.auth import check_api_key
from common.model import check_model_container

router = APIRouter(prefix="/v1/diagnostics", tags=["Diagnostics"])


class CaptureRequestBody(BaseModel):
    prompts: List[str]
    tokenized: bool = False
    sites: List[str] = Field(default_factory=lambda: ["residual_stream_post_layer"])
    layers: Optional[List[int]] = None
    position: Union[str, int] = "last_prompt_token"
    stream_mode: str = "mean"
    max_think_tokens: int = 1400
    control_vector: Optional[str] = None


class LogprobsRequestBody(BaseModel):
    prompt: str
    continuation: Optional[str] = None
    top_k: int = 64
    max_positions: int = 50
    include_prompt_nll: bool = False
    control_vector: Optional[str] = None
    target_token_ids: Optional[List[List[int]]] = None


@router.get(
    "/info",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def diagnostics_info() -> dict[str, Any]:
    """Return live model, quantization, cache, and template metadata."""
    return model.container.diagnostics_info()


@router.post(
    "/capture",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def diagnostics_capture(body: CaptureRequestBody) -> Response:
    """Run prompt-only hidden-state capture and return binary `.safetensors`."""
    raw = await model.container.diagnostics_capture(
        prompts=body.prompts,
        sites=body.sites,
        layers=body.layers,
        position=body.position,
        stream_mode=body.stream_mode,
        max_think_tokens=body.max_think_tokens,
        control_vector_name=body.control_vector,
    )
    return Response(content=raw, media_type="application/octet-stream")


@router.post(
    "/control_vectors",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def register_ephemeral_control_vector(
    request: Request,
    name: Optional[str] = Query(default=None),
) -> dict[str, Any]:
    """Validate and register an ephemeral control vector in memory."""
    content_type = (request.headers.get("content-type") or "").lower()
    vec_name = name or request.headers.get("x-control-vector-name")
    raw_bytes: bytes

    if "multipart/form-data" in content_type:
        form = await request.form()
        if not vec_name:
            form_name = form.get("name")
            if isinstance(form_name, str) and form_name:
                vec_name = form_name
        file_item = form.get("file")
        if file_item is None or not hasattr(file_item, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload")
        raw_bytes = await file_item.read()
    else:
        raw_bytes = await request.body()

    if not vec_name:
        raise HTTPException(status_code=400, detail="Missing control vector 'name' parameter")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty control vector payload")

    return model.container.register_control_vector_bytes(vec_name, raw_bytes)


@router.delete(
    "/control_vectors/{name}",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def unregister_ephemeral_control_vector(name: str) -> dict[str, Any]:
    """Remove a registered control vector from memory."""
    existed = model.container.unregister_control_vector(name)
    if not existed:
        raise HTTPException(status_code=404, detail=f"Control vector {name!r} not found")
    return {"deleted": True}


@router.post(
    "/logprobs",
    dependencies=[Depends(check_api_key), Depends(check_model_container)],
)
async def diagnostics_logprobs(body: LogprobsRequestBody) -> dict[str, Any]:
    """Compute teacher-forced top-k next-token log-probabilities."""
    return await model.container.diagnostics_logprobs(
        prompt=body.prompt,
        continuation=body.continuation,
        top_k=body.top_k,
        max_positions=body.max_positions,
        include_prompt_nll=body.include_prompt_nll,
        control_vector_name=body.control_vector,
        target_token_ids=body.target_token_ids,
    )
