@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Khong tim thay moi truong ao .venv\Scripts\python.exe
    pause
    exit /b 1
)
echo Dang khoi dong KG Captioning Research Demo (Streamlit)...
".venv\Scripts\python.exe" -B -X utf8 -m streamlit run scripts\demo_app.py --server.headless false
endlocal
