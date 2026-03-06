@echo off
setlocal enabledelayedexpansion

:: ==================================================
:: INSTALADOR DO DETECTOR DE SONO + WHATSAPP
:: Desenvolvido com VS Code + Anaconda Navigator
:: ==================================================

echo ==================================================
echo   INSTALANDO DETECTOR DE SONO + WHATSAPP
echo ==================================================
echo.

:: 1. Define pasta de instalação
set "INSTALL_DIR=%PROGRAMFILES%\SleepDetectorWhatsApp"

:: 2. Cria a pasta se não existir
if not exist "%INSTALL_DIR%" mkdir "%INSTALL_DIR%"

:: 3. Copia TODOS os arquivos do projeto
echo Copiando arquivos para %INSTALL_DIR% ...
xcopy . "%INSTALL_DIR%" /E /H /C /I /Y >nul

:: 4. Configura para INICIAR AUTOMATICAMENTE na ligagem do notebook
echo Configurando autostart...
set "STARTUP_DIR=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup"
copy "%INSTALL_DIR%\sleep_detector_whatsapp.exe" "%STARTUP_DIR%\" >nul

echo.
echo ==================================================
echo   INSTALAÇÃO CONCLUÍDA!
echo   O detector iniciará AUTOMATICAMENTE sempre que
echo   você ligar o notebook e rodará EM SEGUNDO PLANO.
echo.
echo   Para verificar o funcionamento, abra:
echo   %INSTALL_DIR%\sleep_detector.log
echo ==================================================
pause