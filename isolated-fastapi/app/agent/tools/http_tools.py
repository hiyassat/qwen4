from urllib.parse import urlparse

import httpx

from app.agent.tools.base import BaseTool, ToolResult
from app.config import settings


def _host_allowed(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in settings.allowed_http_hosts


class HttpGetTool(BaseTool):
    name = "http_get"
    description = "Perform an HTTP GET to an allowlisted external host."
    parameters_schema = {
        "type": "object",
        "properties": {"url": {"type": "string"}},
        "required": ["url"],
    }

    def run(self, arguments: dict) -> ToolResult:
        url = arguments["url"]
        if not _host_allowed(url):
            return ToolResult(
                success=False,
                output="",
                error=f"Host not in allowlist: {settings.allowed_http_hosts}",
            )
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.get(url)
            body = resp.text[:4000]
            return ToolResult(
                success=resp.is_success,
                output=body,
                data={"status_code": resp.status_code, "url": url},
                error=None if resp.is_success else f"HTTP {resp.status_code}",
            )
        except httpx.HTTPError as exc:
            return ToolResult(success=False, output="", error=str(exc))


class HttpPostTool(BaseTool):
    name = "http_post"
    description = "Perform an HTTP POST to an allowlisted external host."
    parameters_schema = {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "json_body": {"type": "object"},
        },
        "required": ["url"],
    }

    def run(self, arguments: dict) -> ToolResult:
        url = arguments["url"]
        if not _host_allowed(url):
            return ToolResult(success=False, output="", error="Host not in allowlist")
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(url, json=arguments.get("json_body"))
            body = resp.text[:4000]
            return ToolResult(
                success=resp.is_success,
                output=body,
                data={"status_code": resp.status_code},
                error=None if resp.is_success else f"HTTP {resp.status_code}",
            )
        except httpx.HTTPError as exc:
            return ToolResult(success=False, output="", error=str(exc))
