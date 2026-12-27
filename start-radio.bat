@echo off
rem Starts the engine and opens the radio. Leave this window open while you use it.
title Music2Math engine
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (".venv\Scripts\python.exe" main.py serve --open) else (python main.py serve --open)
if errorlevel 1 pause
