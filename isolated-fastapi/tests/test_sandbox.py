import pytest

from app.agent.sandbox import Sandbox, SandboxError


def test_resolve_path_blocks_traversal(isolated_paths):
    sb = Sandbox()
    with pytest.raises(SandboxError, match="traversal"):
        sb.resolve_path("../etc/passwd")


def test_write_read_delete_file(isolated_paths):
    sb = Sandbox()
    sb.write_file("docs/a.txt", "hello")
    assert sb.read_file("docs/a.txt") == "hello"
    assert "a.txt" in sb.list_directory("docs")
    sb.delete_file("docs/a.txt")
    with pytest.raises(SandboxError):
        sb.read_file("docs/a.txt")


def test_list_entries(isolated_paths):
    sb = Sandbox()
    sb.write_file("x.txt", "1")
    entries = sb.list_entries(".")
    names = {e["name"] for e in entries}
    assert "x.txt" in names


def test_sql_query_select(isolated_paths):
    sb = Sandbox()
    sb.sql_query("INSERT INTO agent_notes (title, body) VALUES ('t', 'b')")
    result = sb.sql_query("SELECT title, body FROM agent_notes")
    assert result["type"] == "select"
    assert result["count"] == 1
