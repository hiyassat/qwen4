from app.agent.models import ToolCall
from app.agent.permissions import PermissionGate, RiskLevel


def test_low_risk_no_approval():
    gate = PermissionGate()
    needs, risk, _ = gate.assess(ToolCall(tool="read_file", arguments={"path": "a.txt"}))
    assert needs is False
    assert risk == RiskLevel.LOW


def test_high_risk_requires_approval():
    gate = PermissionGate()
    needs, risk, _ = gate.assess(ToolCall(tool="write_file", arguments={"path": "a.txt"}))
    assert needs is True
    assert risk == RiskLevel.HIGH


def test_ftp_put_requires_approval():
    gate = PermissionGate()
    needs, _, _ = gate.assess(ToolCall(tool="ftp_put", arguments={"path": "a.txt"}))
    assert needs is True
