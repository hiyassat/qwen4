from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.agent.sandbox import SandboxError
from app.ftp.server import ftp_server_manager
from app.ftp.service import ftp_service

router = APIRouter(prefix="/ftp", tags=["ftp"])


class FTPStatusResponse(BaseModel):
    enabled: bool
    running: bool
    bind_host: str
    connect_host: str
    port: int
    user: str
    url: str
    root: str
    passive_ports: str
    masquerade_address: str | None = None
    rest_api: str


class FTPFileEntry(BaseModel):
    name: str
    path: str
    type: str
    size: int | None


class FTPUploadTextRequest(BaseModel):
    path: str = Field(..., min_length=1)
    content: str


class FTPMessageResponse(BaseModel):
    message: str
    path: str


@router.get("/status", response_model=FTPStatusResponse)
def ftp_status() -> FTPStatusResponse:
    data = ftp_server_manager.status()
    return FTPStatusResponse(**data, rest_api="/ftp")


@router.get("/files", response_model=list[FTPFileEntry])
def list_files(path: str = Query(default=".", description="Relative path inside sandbox")) -> list[FTPFileEntry]:
    try:
        return [FTPFileEntry(**entry) for entry in ftp_service.list_files(path)]
    except SandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/download")
def download_file(path: str = Query(..., description="Relative file path inside sandbox")) -> Response:
    try:
        data = ftp_service.read_binary(path)
    except SandboxError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    filename = path.split("/")[-1] or "download.bin"
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/upload", response_model=FTPMessageResponse)
async def upload_file(
    path: str = Query(..., description="Relative destination path inside sandbox"),
    file: UploadFile = File(...),
) -> FTPMessageResponse:
    data = await file.read()
    try:
        message = ftp_service.write_binary(path, data)
        return FTPMessageResponse(message=message, path=path)
    except SandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/upload-text", response_model=FTPMessageResponse)
def upload_text(payload: FTPUploadTextRequest) -> FTPMessageResponse:
    try:
        message = ftp_service.write_text(payload.path, payload.content)
        return FTPMessageResponse(message=message, path=payload.path)
    except SandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/files", response_model=FTPMessageResponse)
def delete_file(path: str = Query(..., description="Relative file path inside sandbox")) -> FTPMessageResponse:
    try:
        message = ftp_service.delete(path)
        return FTPMessageResponse(message=message, path=path)
    except SandboxError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
