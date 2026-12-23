from app.agent.sandbox import SandboxError, sandbox
from app.agent.tools.base import BaseTool, ToolResult


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read a text file inside the sandbox workspace."
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Relative path in sandbox"}},
        "required": ["path"],
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            content = sandbox.read_file(arguments["path"])
            return ToolResult(success=True, output=content[:4000], data={"path": arguments["path"]})
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class WriteFileTool(BaseTool):
    name = "write_file"
    description = "Write or overwrite a text file inside the sandbox workspace."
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


class ListDirectoryTool(BaseTool):
    name = "list_directory"
    description = "List files and folders in a sandbox directory."
    parameters_schema = {
        "type": "object",
        "properties": {"path": {"type": "string", "default": "."}},
    }

    def run(self, arguments: dict) -> ToolResult:
        try:
            items = sandbox.list_directory(arguments.get("path", "."))
            return ToolResult(success=True, output="\n".join(items) or "(empty)", data={"items": items})
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class DeleteFileTool(BaseTool):
    name = "delete_file"
    description = "Delete a file inside the sandbox workspace."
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
