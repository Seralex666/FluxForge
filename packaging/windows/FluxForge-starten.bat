@echo off
rem Startet FluxForge mit sichtbarem Protokoll (hilft bei Fehlersuche).
cd /d "%~dp0"
set RUST_LOG=info
fluxforge.exe > fluxforge-log.txt 2>&1
if errorlevel 1 (
  echo FluxForge wurde mit Fehler beendet. Protokoll: fluxforge-log.txt
  pause
)
