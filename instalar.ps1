<#
  Instala el entorno de SIRSEÑAS en .venv (Python 3.12 + versiones fijas de requisitos.txt)
  y comprueba que los modelos cargan.

      .\instalar.ps1                    # usa C:\Python312\python.exe o, si no está, "py -3.12"
      .\instalar.ps1 -Python C:\ruta\python.exe
#>
param([string]$Python = "")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not $Python) {
    if (Test-Path "C:\Python312\python.exe") { $Python = "C:\Python312\python.exe" }
    else { $Python = (& py -3.12 -c "import sys; print(sys.executable)") }
}
$version = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ([version]$version -lt [version]"3.12") { throw "Se necesita Python 3.12 o posterior (encontrado $version en $Python)" }
Write-Host "Python $version : $Python"

if (-not (Test-Path ".venv\Scripts\python.exe")) { & $Python -m venv .venv }
& .venv\Scripts\python.exe -m pip install --upgrade pip --quiet
& .venv\Scripts\python.exe -m pip install -r requisitos.txt --quiet
if ($LASTEXITCODE -ne 0) { throw "Falló la instalación de requisitos.txt" }
& .venv\Scripts\python.exe -m pip check

Write-Host "`nComprobando la instalación (pruebas rápidas)..."
& .venv\Scripts\python.exe -m pytest pruebas -q -m "not lento"
