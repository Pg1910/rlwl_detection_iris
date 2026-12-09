@echo off
rem Akshaa-infra: starts the local server and opens the app in the browser.
cd /d "%~dp0akshaa_app"
set PYTHONIOENCODING=utf-8
start "" http://127.0.0.1:8600
"%~dp0.venv\Scripts\python.exe" server.py
