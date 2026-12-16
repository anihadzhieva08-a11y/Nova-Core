# Nova-Core: check that everything works, with a real test chat. Run from the repo root
# while Nova-Core runs in another window (scripts\start.ps1):
#   powershell -ExecutionPolicy Bypass -File scripts\check.ps1
# It prints OK / FAIL / SKIP per check and how to fix each FAIL. No chat text or token is printed.
.\.venv\Scripts\nova-core.exe doctor --chat
