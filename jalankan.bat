@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === RontgenMirip ===
python -m pip install -r requirements.txt
if errorlevel 1 goto fail
if exist "data\index_cbmir.npz" goto thumbs
echo.
echo Basis data belum ada. Seret file ZIP atau folder dataset chest_xray ke jendela ini, lalu tekan Enter.
set /p DS=Lokasi dataset: 
set DS=%DS:"=%
python build_index.py --dataset "%DS%"
if errorlevel 1 goto fail
:thumbs
if exist "assets\thumbs\0.jpg" goto run
echo.
echo Gambar hasil pencarian belum dibuat (cukup sekali).
echo Seret file ZIP atau folder dataset ke jendela ini lalu Enter, atau langsung Enter untuk melewati.
set /p DS2=Lokasi dataset: 
if "%DS2%"=="" goto run
set DS2=%DS2:"=%
python prepare_assets.py --dataset "%DS2%"
if errorlevel 1 goto fail
:run
python -m streamlit run app.py
goto end
:fail
echo.
echo Ada langkah yang gagal. Baca pesan error di atas.
:end
pause
