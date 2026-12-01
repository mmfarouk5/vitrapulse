#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Start the interactive VitraPulse demo on Windows.
.DESCRIPTION
    Windows equivalent of scripts/run-local for local development.
    Starts Docker Compose services (Postgres + RustFS), initialises the
    database, provisions demo accounts and launches the FastAPI server.
.PARAMETER InviteDoctor
    When set, creates a doctor invitation for the given email address
    instead of launching the full demo (requires the demo to already
    be running).
#>
param(
    [string]$InviteDoctor
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ROOT   = (Resolve-Path "$PSScriptRoot\..").Path
$STATE  = "$ROOT\artifacts\local\launcher"
$BUNDLE = "$ROOT\models\bundle.pt"

function Get-Password {
    $pf = "$STATE\password"
    if (-not (Test-Path $pf)) {
        $pw = -join ((97..122 + 65..90 + 48..57) | Get-Random -Count 48 | ForEach-Object { [char]$_ })
        New-Item -ItemType File -Force -Path $pf | Out-Null
        Set-Content -NoNewline -Path $pf -Value $pw
    }
    return Get-Content -Raw $pf
}

function Get-LocalEnv($password) {
    $env:VP_LOCAL_PASSWORD = $password
    $env:VP_POSTGRES_PORT  = "0"
    $env:VP_OBJECT_PORT    = "0"
    $env:VP_BUNDLE         = if ($env:VP_BUNDLE) { $env:VP_BUNDLE } else { $BUNDLE }
}

function Resolve-Ports {
    $pgAddr  = & docker compose -p vitrapulse-local-demo port postgres 5432 2>$null
    $s3Addr  = & docker compose -p vitrapulse-local-demo port objects  9000 2>$null
    if (-not $pgAddr -or -not $s3Addr) { throw "Could not resolve Docker service ports." }
    $env:VP_POSTGRES_PORT = ($pgAddr -split ":")[-1].Trim()
    $env:VP_OBJECT_PORT   = ($s3Addr -split ":")[-1].Trim()
}

function Set-ServiceEnv($pgPort, $s3Port, $password) {
    $env:AWS_ACCESS_KEY_ID         = "vitrapulse"
    $env:AWS_SECRET_ACCESS_KEY     = $password
    $env:AWS_REGION                = "us-east-1"
    $env:AWS_EC2_METADATA_DISABLED = "true"
    $env:VP_DATABASE_URL           = "postgresql://vitrapulse:${password}@127.0.0.1:${pgPort}/vitrapulse"
    $env:VP_S3_ENDPOINT            = "http://127.0.0.1:${s3Port}"
    $env:VP_BUCKET                 = if ($env:VP_BUCKET) { $env:VP_BUCKET } else { "vitrapulse-originals" }
}

function Invoke-Service {
    param([string[]]$ServiceArgs)
    & uv run python -m vitrapulse.service @ServiceArgs
    if ($LASTEXITCODE -ne 0) { throw "Service command failed: $ServiceArgs" }
}

function Get-Account($role) {
    $path = "$STATE\$role.json"
    if (-not (Test-Path $path)) {
        $output = & uv run python -m vitrapulse.service user $role
        if ($LASTEXITCODE -ne 0) { throw "Failed to provision $role account." }
        Set-Content -Path $path -Value $output
    }
    $creds = Get-Content -Raw $path | ConvertFrom-Json
    $info  = & uv run python -m vitrapulse.service user-info $creds.id | ConvertFrom-Json
    if ($info.deleted) { return $null }
    return $creds
}

# ── invite-doctor sub-command ─────────────────────────────────────────────────
if ($InviteDoctor) {
    if (-not (Test-Path "$STATE\password")) {
        Write-Error "Start scripts\run-local.ps1 before creating an invitation."
        exit 1
    }
    Push-Location $ROOT
    try {
        $pw = Get-Password
        Resolve-Ports
        Set-ServiceEnv $env:VP_POSTGRES_PORT $env:VP_OBJECT_PORT $pw
        Invoke-Service "invite-doctor", $InviteDoctor
    } finally {
        Pop-Location
    }
    exit 0
}

# ── main launch ───────────────────────────────────────────────────────────────
Push-Location $ROOT
try {
    New-Item -ItemType Directory -Force -Path $STATE | Out-Null

    # Sync dependencies
    uv sync --locked
    if ($LASTEXITCODE -ne 0) { throw "uv sync failed." }

    $password = Get-Password
    Get-LocalEnv $password

    # Start Docker Compose services
    Write-Host "Starting Docker Compose services..."
    docker compose -p vitrapulse-local-demo `
        -f compose.yaml `
        up -d --wait
    if ($LASTEXITCODE -ne 0) { throw "docker compose up failed." }

    Resolve-Ports
    Set-ServiceEnv $env:VP_POSTGRES_PORT $env:VP_OBJECT_PORT $password

    # Initialise the database and object bucket
    Write-Host "Initialising database..."
    Invoke-Service "init"

    # Provision demo accounts
    $patient = Get-Account "patient"
    $doctor  = Get-Account "doctor"
    if ($patient -and $doctor) {
        Invoke-Service "assign", $patient.id, $doctor.id
    }

    # Pick a free port for the web server
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $webPort = $listener.LocalEndpoint.Port
    $listener.Stop()

    # Choose scoring mode
    $bundlePath = $env:VP_BUNDLE
    $scoringPaused = ($env:VP_SCORING_PAUSED -eq "1") -or (-not (Test-Path $bundlePath))
    $workerArgs = if ($scoringPaused) { @("worker", "--paused") } else { @("worker") }

    # Launch background worker
    $workerJob = Start-Job -ScriptBlock {
        param($root, $args_, $env_)
        Set-Location $root
        foreach ($kv in $env_.GetEnumerator()) { [System.Environment]::SetEnvironmentVariable($kv.Key, $kv.Value) }
        & uv run python -m vitrapulse.service @args_
    } -ArgumentList $ROOT, $workerArgs, @{
        VP_DATABASE_URL           = $env:VP_DATABASE_URL
        VP_S3_ENDPOINT            = $env:VP_S3_ENDPOINT
        VP_BUCKET                 = $env:VP_BUCKET
        VP_BUNDLE                 = $env:VP_BUNDLE
        AWS_ACCESS_KEY_ID         = $env:AWS_ACCESS_KEY_ID
        AWS_SECRET_ACCESS_KEY     = $env:AWS_SECRET_ACCESS_KEY
        AWS_REGION                = $env:AWS_REGION
        AWS_EC2_METADATA_DISABLED = $env:AWS_EC2_METADATA_DISABLED
    }

    # Launch uvicorn API server
    $apiJob = Start-Job -ScriptBlock {
        param($root, $port, $env_)
        Set-Location $root
        foreach ($kv in $env_.GetEnumerator()) { [System.Environment]::SetEnvironmentVariable($kv.Key, $kv.Value) }
        & uv run uvicorn vitrapulse.service.api:create_app `
            --factory --no-access-log `
            --host 127.0.0.1 --port $port
    } -ArgumentList $ROOT, $webPort, @{
        VP_DATABASE_URL           = $env:VP_DATABASE_URL
        VP_S3_ENDPOINT            = $env:VP_S3_ENDPOINT
        VP_BUCKET                 = $env:VP_BUCKET
        VP_BUNDLE                 = $env:VP_BUNDLE
        AWS_ACCESS_KEY_ID         = $env:AWS_ACCESS_KEY_ID
        AWS_SECRET_ACCESS_KEY     = $env:AWS_SECRET_ACCESS_KEY
        AWS_REGION                = $env:AWS_REGION
        AWS_EC2_METADATA_DISABLED = $env:AWS_EC2_METADATA_DISABLED
    }

    $scoringStatus = if ($scoringPaused) { "Scoring paused (no bundle)" } else { "Model: $bundlePath" }
    Write-Host ""
    Write-Host "==================================================================="
    Write-Host "  Open http://127.0.0.1:$webPort in your browser. $scoringStatus"
    if ($patient -and $patient.PSObject.Properties['password']) {
        Write-Host "  Patient : $($patient.email)  Password: $($patient.password)"
    }
    if ($doctor -and $doctor.PSObject.Properties['password']) {
        Write-Host "  Doctor  : $($doctor.email)  Password: $($doctor.password)"
    }
    Write-Host "  Press Ctrl+C to stop. Accounts and recordings are saved."
    Write-Host "==================================================================="

    # Keep running until a job exits or the user interrupts
    try {
        while ($true) {
            if ($workerJob.State -ne "Running" -or $apiJob.State -ne "Running") {
                Write-Host "Worker or API exited. Output:"
                Receive-Job $workerJob
                Receive-Job $apiJob
                break
            }
            Start-Sleep -Seconds 1
        }
    } finally {
        Stop-Job  $workerJob, $apiJob -ErrorAction SilentlyContinue
        Remove-Job $workerJob, $apiJob -ErrorAction SilentlyContinue
        docker compose -p vitrapulse-local-demo down
    }
} finally {
    Pop-Location
}
