import httpx

from app.agent.tools.base import BaseTool, ToolResult


class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web via DuckDuckGo Instant Answer API (no API key required)."
    parameters_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    def run(self, arguments: dict) -> ToolResult:
        query = arguments["query"]
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_redirect": 1, "no_html": 1}
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=params)
            data = resp.json()
            abstract = data.get("AbstractText") or data.get("Answer") or ""
            related = [t.get("Text", "") for t in data.get("RelatedTopics", []) if isinstance(t, dict)][:5]
            output = abstract or "\n".join(related) or "No direct answer found."
            return ToolResult(
                success=True,
                output=output[:4000],
                data={"query": query, "source": data.get("AbstractURL")},
            )
        except httpx.HTTPError as exc:
            return ToolResult(success=False, output="", error=str(exc))
