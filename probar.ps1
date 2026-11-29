<#
  Pruebas automáticas.

      .\probar.ps1            # rápidas (≈1 min): modelos, características, API
      .\probar.ps1 -Todo      # además el entrenamiento de punta a punta con 30 videos (≈10 min)
#>
param([switch]$Todo)

Set-Location $PSScriptRoot
if ($Todo) { & .venv\Scripts\python.exe -m pytest pruebas -v }
else { & .venv\Scripts\python.exe -m pytest pruebas -v -m "not lento" }
exit $LASTEXITCODE
