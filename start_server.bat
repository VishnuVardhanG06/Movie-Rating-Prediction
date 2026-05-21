@echo off
:: ─────────────────────────────────────────────
:: start_server.bat — One-click server launcher
:: Kills any process on the configured port, then starts
:: the CineRank FastAPI server cleanly.
:: ─────────────────────────────────────────────

set PORT=8001

echo.
echo  CineRank — Starting API Server
echo  ================================

:: Find and kill any process using the configured port
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$pids = @(Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique); " ^
  "foreach ($pidToStop in $pids) { Write-Host (' [*] Killing existing process on port %PORT% (PID {0})...' -f $pidToStop); Stop-Process -Id $pidToStop -Force -ErrorAction SilentlyContinue }"

:: Small pause to let OS release the port
timeout /t 1 /nobreak >nul

:: Start the server
echo  [+] Starting uvicorn on http://127.0.0.1:%PORT%
echo  [+] Press Ctrl+C to stop the server
echo.
py -m uvicorn app:app --host 127.0.0.1 --port %PORT%
