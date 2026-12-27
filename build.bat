@echo off
cd /d "%~dp0"
python -m PyInstaller --noconfirm --clean --onefile --windowed --name ModelDock --icon dock.ico --hidden-import pystray._win32 --add-data "LICENSE;." --add-data "notices;notices" app.py
