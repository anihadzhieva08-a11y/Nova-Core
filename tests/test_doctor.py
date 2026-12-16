"""nova-core doctor: plain OK/FAIL lines with a fix, never a crash."""

from nova_core import cli


def test_doctor_reports_missing_ollama_and_core(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NOVA_CORE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NOVA_CORE_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setattr(cli, "BASE", "http://127.0.0.1:9")
    code = cli.main(["doctor"])
    out = capsys.readouterr().out
    assert code == 1
    assert "[ OK ] token file" in out
    assert "[FAIL] Ollama at http://127.0.0.1:9" in out and "Start Ollama" in out
    assert "[FAIL] Nova-Core on" in out and "nova-core serve" in out
    token = (tmp_path / "token").read_text().strip()
    assert token not in out  # never prints the token
