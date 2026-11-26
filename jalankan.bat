@echo off
cd /d "%~dp0"
echo Memasang library (sekali saja)...
python -m pip install -r requirements.txt --quiet
echo.
python server.py
pause
