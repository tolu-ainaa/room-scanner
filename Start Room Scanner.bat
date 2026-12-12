@echo off
cd /d "%~dp0"
set GRADIO_ANALYTICS_ENABLED=False
echo Starting Room Scanner... your browser will open in a moment.
echo Keep this window open while you use it. Close it to stop.
".venv\Scripts\python.exe" app.py
pause
