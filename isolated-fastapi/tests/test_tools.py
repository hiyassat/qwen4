from app.agent.tools.registry import tool_registry


def test_list_directory_tool(isolated_paths):
    tool_registry.execute("write_file", {"path": "t.txt", "content": "x"})
    result = tool_registry.execute("list_directory", {"path": "."})
    assert result.success
    assert "t.txt" in result.output


def test_ftp_tools(isolated_paths):
    tool_registry.execute("ftp_put", {"path": "ftp/x.txt", "content": "data"})
    got = tool_registry.execute("ftp_get", {"path": "ftp/x.txt"})
    assert got.success
    assert "data" in got.output
