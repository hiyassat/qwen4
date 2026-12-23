from app.agent.audit import AuditLogger


def test_audit_log_chain(isolated_paths):
    logger = AuditLogger()
    e1 = logger.log("test_event", {"a": 1}, run_id="r1")
    e2 = logger.log("test_event", {"b": 2}, run_id="r1")
    assert e1["prev_hash"] == "genesis"
    assert e2["prev_hash"] == e1["hash"]
    logs = logger.list_logs(limit=10, run_id="r1")
    assert len(logs) == 2
