@echo off
rem Starts the engine in the background and opens the radio. The first time it asks
rem whether the radio's web page may start the engine by itself from then on.
title Music2Math
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" src\engine.py start
if errorlevel 1 (pause) else (timeout /t 6 >nul 2>nul)
