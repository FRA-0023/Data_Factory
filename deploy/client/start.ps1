param(
    [Parameter(Position = 0)]
    [ValidateSet("api", "batch")]
    [string]$Mode = "api",
    [switch]$NoBrowser,
    [switch]$NonInteractive
)

$ErrorActionPreference = "Stop"

foreach ($dir in @("inbox", "results", "data", "domain_contracts")) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir | Out-Null
    }
}

if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
    } else {
        New-Item -ItemType File -Path ".env" | Out-Null
    }

    if (-not $NonInteractive) {
        Write-Host ""
        Write-Host "=== Configurazione iniziale Data Factory OS ===" -ForegroundColor Cyan
        $licKey = Read-Host "Inserisci la License Key (oppure Invio per saltare)"
        $gemKey = Read-Host "Inserisci la Gemini API Key (oppure Invio per usare Dry-Run / configurare dopo)"

        $content = Get-Content ".env" -Raw
        if ($licKey) {
            if ($content -match "(?m)^DATA_FACTORY_LICENSE_KEY=.*") {
                $content = $content -replace "(?m)^DATA_FACTORY_LICENSE_KEY=.*", "DATA_FACTORY_LICENSE_KEY=$licKey"
            } else {
                $content += "`nDATA_FACTORY_LICENSE_KEY=$licKey"
            }
        }
        if ($gemKey) {
            if ($content -match "(?m)^GEMINI_API_KEY=.*") {
                $content = $content -replace "(?m)^GEMINI_API_KEY=.*", "GEMINI_API_KEY=$gemKey"
            } else {
                $content += "`nGEMINI_API_KEY=$gemKey"
            }
        }
        Set-Content -Path ".env" -Value $content -Encoding UTF8
        Write-Host "Configurazione salvata in .env." -ForegroundColor Green
    }
}

Write-Host "Checking for Data Factory OS updates..." -ForegroundColor Cyan
$env:DF_PULL_POLICY = "always"
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
docker compose pull --quiet 2>$null
$pullExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref

if ($pullExit -ne 0) {
    Write-Host "Registry unreachable; starting with cached local image." -ForegroundColor Yellow
    $env:DF_PULL_POLICY = "missing"
}

if ($Mode -eq "batch") {
    docker compose --profile batch run --rm batch-inbox
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    docker compose up -d --remove-orphans
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "Attesa avvio servizio su http://localhost:8000 ..." -ForegroundColor Cyan
    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "http://localhost:8000/health" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }

    docker compose ps
    if ($ready) {
        Write-Host "Data Factory OS attivo: http://localhost:8000" -ForegroundColor Green
        if (-not $NoBrowser) {
            Start-Process "http://localhost:8000"
        }
    }
}
