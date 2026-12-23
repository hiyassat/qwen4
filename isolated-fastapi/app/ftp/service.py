from app.agent.sandbox import SandboxError, sandbox
from app.config import settings


class FTPService:
    """HTTP-facing file operations on the same sandbox tree used by the FTP server."""

    def list_files(self, path: str = ".") -> list[dict]:
        return sandbox.list_entries(path)

    def read_text(self, path: str) -> str:
        return sandbox.read_file(path)

    def read_binary(self, path: str) -> bytes:
        return sandbox.read_bytes(path, max_bytes=settings.ftp_max_upload_bytes)

    def write_text(self, path: str, content: str) -> str:
        return sandbox.write_file(path, content)

    def write_binary(self, path: str, data: bytes) -> str:
        limit = settings.ftp_max_upload_bytes
        if limit is not None and len(data) > limit:
            raise SandboxError(f"Upload exceeds max size ({limit} bytes)")
        return sandbox.write_bytes(path, data)

    def delete(self, path: str) -> str:
        return sandbox.delete_file(path)


ftp_service = FTPService()
