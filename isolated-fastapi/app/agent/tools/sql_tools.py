from app.agent.sandbox import SandboxError, sandbox
from app.agent.tools.base import BaseTool, ToolResult


class SqlQueryTool(BaseTool):
    name = "sql_query"
    description = "Run a read-only SQL SELECT against the sandbox SQLite database."
    parameters_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def run(self, arguments: dict) -> ToolResult:
        query = arguments["query"].strip()
        if not query.upper().startswith("SELECT"):
            return ToolResult(success=False, output="", error="sql_query only allows SELECT statements")
        try:
            result = sandbox.sql_query(query)
            return ToolResult(success=True, output=str(result), data=result)
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class SqlExecuteTool(BaseTool):
    name = "sql_execute"
    description = "Run a write SQL statement (INSERT/UPDATE/DELETE) in sandbox SQLite."
    parameters_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def run(self, arguments: dict) -> ToolResult:
        query = arguments["query"].strip().upper()
        if query.startswith("SELECT"):
            return ToolResult(success=False, output="", error="Use sql_query for SELECT")
        try:
            result = sandbox.sql_query(arguments["query"])
            return ToolResult(success=True, output=str(result), data=result)
        except SandboxError as exc:
            return ToolResult(success=False, output="", error=str(exc))
