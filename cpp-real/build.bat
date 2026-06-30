@echo off
cd /d "%~dp0"
echo Cleaning old build folder...
rmdir /s /q build 2>nul

echo Configuring CMake...
cmake -G "Visual Studio 17 2022" -A x64 -B build

if %ERRORLEVEL% neq 0 (
    echo.
    echo ==========================================================================
    echo ERROR: CMake configuration failed!
    echo If you see weird characters in the error, this is because
    echo MinGW Makefiles cannot handle Unicode characters in the folder path!
    echo Please move the project to a path with only English characters.
    echo ==========================================================================
    exit /b %ERRORLEVEL%
)

echo Building project...
cmake --build build

if %ERRORLEVEL% equ 0 (
    echo.
    echo Build successful! You can run the tests with: 
    echo linear regression with seal: .\cpp-real\build\Debug\test_lr_seal.exe
    echo decision tree with seal: .\cpp-real\build\Debug\test_dt_seal.exe
    echo linear regression with helib: .\cpp-real\build\Debug\test_lr_helib.exe
    echo decision tree with helib: .\cpp-real\build\Debug\test_dt_helib.exe
) else (
    echo.
    echo Build failed!
)
