<#
  Entrenamiento completo en ESTE equipo (sin Colab), con el mismo código y las mismas versiones.
  Los resultados quedan en trabajo\ y el zip final en trabajo\modelos_sirsenas.zip.

      .\entrenar_local.ps1                        # p1 → p6 con los 4 modelos
      .\entrenar_local.ps1 -Modelos lstm          # solo la LSTM principal
      .\entrenar_local.ps1 -Instalar              # al final, instala el zip en modelos\

  Tiempos aproximados en CPU: extracción 1–2 h (se omite si trabajo\landmarks ya tiene los puntos,
  p. ej. copiados de Mi unidad\sirsenas\trabajo\landmarks), cada LSTM 1–2 h, la ST-GCN varias horas.
  En Colab con GPU los 4 modelos tardan alrededor de 1 h 30 min.
#>
param([string[]]$Modelos = @("lstm_manos", "lstm", "lstm_mejorada", "stgcn"), [int]$Procesos = 3, [switch]$Instalar)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:TF_CPP_MIN_LOG_LEVEL = "2"

function Paso($script, [string[]]$argumentos) {
    Write-Host "`n=== $script $argumentos" -ForegroundColor Cyan
    & $py "entrenamiento\$script" @argumentos
    if ($LASTEXITCODE -ne 0) { throw "Falló $script" }
}

Paso "p1_extraer.py" @("--procesos", "$Procesos")
Paso "p2_tensores.py" @()
Paso "p3_entrenar.py" $Modelos
Paso "p4_evaluar.py" @()
Paso "p5_exportar.py" @()
Paso "p6_probar.py" @()
if ($Instalar) { & $py herramientas\importar_modelos.py "trabajo\modelos_sirsenas.zip" }
