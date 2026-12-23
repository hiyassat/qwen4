from app.agent.tools.base import BaseTool, ToolResult
from app.agent.tools.file_tools import DeleteFileTool, ListDirectoryTool, ReadFileTool, WriteFileTool
from app.agent.tools.ftp_tools import FtpDeleteTool, FtpGetTool, FtpListTool, FtpPutTool
from app.agent.tools.http_tools import HttpGetTool, HttpPostTool
from app.agent.tools.search_tools import WebSearchTool
from app.agent.tools.sql_tools import SqlExecuteTool, SqlQueryTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        for tool in [
            ReadFileTool(),
            WriteFileTool(),
            ListDirectoryTool(),
            DeleteFileTool(),
            HttpGetTool(),
            HttpPostTool(),
            SqlQueryTool(),
            SqlExecuteTool(),
            WebSearchTool(),
            FtpListTool(),
            FtpGetTool(),
            FtpPutTool(),
            FtpDeleteTool(),
        ]:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> ToolResult:
        tool = self.get(name)
        if not tool:
            return ToolResult(success=False, output="", error=f"Unknown tool: {name}")
        return tool.run(arguments)


tool_registry = ToolRegistry()
