@echo off
REM Vedra AI V6.2 - Windows Startup Script
echo Vedra AI V6.2 starting...
pip install -r requirements.txt -q
python start.py %*
