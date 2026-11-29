<#
  Inicia el prototipo SIRSEÑAS en http://localhost:8060

      .\iniciar.ps1                 # solo en este equipo
      .\iniciar.ps1 -Publico        # además abre un enlace https temporal (Cloudflare) para probar
                                    # desde celulares u otros equipos; cualquiera con el enlace entra
      .\iniciar.ps1 -Puerto 8070
#>
param([int]$Puerto = 8060, [switch]$Publico)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Primero ejecuta .\instalar.ps1" }
if (-not (Test-Path "modelos\oficial.json")) { throw "No hay modelos en modelos\ : instala unos con .\importar_modelos.ps1 modelos_sirsenas.zip" }

if ($Publico) {
    $cf = (Get-Command cloudflared -ErrorAction SilentlyContinue).Source
    if (-not $cf -and (Test-Path "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe")) { $cf = "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe" }
    if (-not $cf) { throw "Instala cloudflared:  winget install --id Cloudflare.cloudflared" }
    $log = Join-Path $env:TEMP "sirsenas_tunel.log"
    $tunel = Start-Process $cf -ArgumentList "tunnel --no-autoupdate --url http://localhost:$Puerto" -RedirectStandardError $log -PassThru -WindowStyle Hidden
    $url = $null
    for ($i = 0; $i -lt 30 -and -not $url; $i++) {
        Start-Sleep 1
        $url = (Select-String -Path $log -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" -ErrorAction SilentlyContinue | Select-Object -First 1).Matches.Value
    }
    if ($url) { Write-Host "`n  Enlace público (temporal): $url`n" -ForegroundColor Green } else { Write-Warning "No se obtuvo el enlace; revisa $log" }
}

try {
    & .venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port $Puerto
} finally {
    if ($tunel) { Stop-Process -Id $tunel.Id -ErrorAction SilentlyContinue }
}
