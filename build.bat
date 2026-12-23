@echo off
cd /d "%~dp0"
py -m venv .venv || goto fail
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt pyinstaller || goto fail
pyinstaller --noconfirm --clean --onefile --windowed --name "PhantomCrew" --icon logo.ico --add-data "logo.png;." --add-data "logo.ico;." --collect-all customtkinter --collect-all imageio_ffmpeg phantom_crew.py || goto fail
echo.
echo Done. Your app is dist\PhantomCrew.exe
pause
exit /b 0
:fail
echo Build failed. Read the error above. Python 3 from python.org must be installed.
pause
exit /b 1
