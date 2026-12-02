<#
  Instala en modelos_importados\ los modelos de un entrenamiento (el zip que baja de Colab o el de entrenar_local.ps1).
  Verifica cada modelo antes de instalarlo y guarda los anteriores en modelos_respaldo\.

      .\importar_modelos.ps1 "$env:USERPROFILE\Downloads\modelos_sirsenas.zip"
#>
param([Parameter(Mandatory = $true)][string]$Zip)

Set-Location $PSScriptRoot
& .venv\Scripts\python.exe herramientas\importar_modelos.py $Zip
exit $LASTEXITCODE
