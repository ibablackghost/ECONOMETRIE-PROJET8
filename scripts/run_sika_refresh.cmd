@echo off
cd /d "C:\Users\idiagne\Desktop\econometrie-test"
echo ===== %date% %time% =====>> "C:\Users\idiagne\Desktop\econometrie-test\logs\sika_refresh.log"
"C:\Users\idiagne\Desktop\econometrie-test\.venv\Scripts\python.exe" "C:\Users\idiagne\Desktop\econometrie-test\sika_refresh.py" --days 90 >> "C:\Users\idiagne\Desktop\econometrie-test\logs\sika_refresh.log" 2>&1
