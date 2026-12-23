from app.agent.sandbox import SandboxError, sandbox
from app.agent.tools.base import BaseTool, ToolResult


class FtpListTool(BaseTool):
    name = "ftp_list"
    description = "List files and folders in the FTP/sandbox workspace."
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            entries = sandbox.list_entries(arguments.get("path", "."))
            lines = [f"{e['type']:4} {e['path']}" + (f" ({e['size']} bytes)" if e['size'] is not None else "") for e in entries]
            return ToolResult(success=True, output="\n".join(lines) or "(empty)", data={"entries": entries})
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class FtpGetTool(BaseTool):
    name = "ftp_get"
    description = "Download/read a file from the FTP/sandbox workspace."
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            content = sandbox.read_file(arguments["path"])
            return ToolResult(success=True, output=content[:4000], data={"path": arguments["path"]})
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class FtpPutTool(BaseTool):
    name = "ftp_put"
    description = "Upload/write a text file to the FTP/sandbox workspace."
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            msg = sandbox.write_file(arguments["path"], arguments["content"])
            return ToolResult(success=True, output=msg)
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class FtpDeleteTool(BaseTool):
    name = "ftp_delete"
    description = "Delete a file from the FTP/sandbox workspace."
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            msg = sandbox.delete_file(arguments["path"])
            return ToolResult(success=True, output=msg)
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))
