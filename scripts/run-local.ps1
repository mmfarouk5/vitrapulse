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
        [System.IO.File]::WriteAllText($pf, $pw, [System.Text.UTF8Encoding]::new($false))
    }
    return (Get-Content -Raw $pf).Trim()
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
    $creds = $null
    $info = $null
    if (Test-Path $path) {
        $creds = Get-Content -Raw $path | ConvertFrom-Json
        $prevAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $infoRaw = & uv run python -m vitrapulse.service user-info $creds.id 2>&1
            $infoExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevAction
        }
        $infoText = ($infoRaw | ForEach-Object { $_.ToString() }) -join "`n"
        if ($infoExit -eq 0) {
            $info = $infoText | ConvertFrom-Json
        } elseif ($infoText -match "Account ID does not exist") {
            Remove-Item -Force -Path $path
            $creds = $null
        } else {
            throw "Failed to inspect $role account: $infoText"
        }
    }
    if (-not $creds) {
        $output = & uv run python -m vitrapulse.service user $role
        if ($LASTEXITCODE -ne 0) { throw "Failed to provision $role account." }
        [System.IO.File]::WriteAllText($path, ($output -join "`n"), [System.Text.UTF8Encoding]::new($false))
        $creds = Get-Content -Raw $path | ConvertFrom-Json
        $info  = & uv run python -m vitrapulse.service user-info $creds.id | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw "Failed to inspect $role account." }
    }
    if ($info.deleted) {
        $deletedJson = @{ id = $creds.id; deleted = $true } | ConvertTo-Json -Compress
        [System.IO.File]::WriteAllText($path, "$deletedJson`n", [System.Text.UTF8Encoding]::new($false))
        return $null
    }
    $updated = $false
    if ($info.email -and (-not $creds.PSObject.Properties['email'] -or $creds.email -ne $info.email)) {
        $creds | Add-Member -NotePropertyName email -NotePropertyValue $info.email -Force
        $updated = $true
    }
    if (-not $creds.PSObject.Properties['email']) {
        $bytes = New-Object byte[] 18
        $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
        try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
        $pw = ([Convert]::ToBase64String($bytes) -replace '\+', '-' -replace '/', '_' -replace '=', '')
        $email = "$role@vitrapulse.test"
        $pw | & uv run python -m vitrapulse.service set-password $creds.id $email
        if ($LASTEXITCODE -ne 0) { throw "Failed to set password for $role account." }
        $creds | Add-Member -NotePropertyName email -NotePropertyValue $email -Force
        $creds | Add-Member -NotePropertyName password -NotePropertyValue $pw -Force
        $updated = $true
    }
    if ($updated) {
        $json = $creds | ConvertTo-Json -Compress
        [System.IO.File]::WriteAllText($path, "$json`n", [System.Text.UTF8Encoding]::new($false))
    }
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
    try {
        Invoke-Service "init"
    } catch {
        Write-Warning "Database or object initialisation failed. If artifacts\local\launcher\password changed after an older Postgres volume was created, reset it with: docker compose -p vitrapulse-local-demo down -v"
        throw
    }

    # Provision demo accounts
    $patient = Get-Account "patient"
    $doctor  = Get-Account "doctor"
    if ($patient -and $doctor) {
        Invoke-Service "assign", $patient.id, $doctor.id
    }

    $python = (& uv run python -c "import sys; print(sys.executable)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $python)) {
        throw "Could not resolve virtual environment Python executable."
    }

    # Use fixed web server port 8000 by default (override via VP_WEB_PORT)
    $webPort = if ($env:VP_WEB_PORT) { [int]$env:VP_WEB_PORT } else { 8000 }
    if ($webPort -lt 1 -or $webPort -gt 65535) {
        throw "Invalid VP_WEB_PORT '$webPort'; expected 1-65535."
    }
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $webPort)
    try {
        $listener.Start()
    } catch {
        throw "Port $webPort is already in use. Stop the process using http://127.0.0.1:$webPort or set VP_WEB_PORT."
    } finally {
        $listener.Stop()
    }

    # Choose scoring mode
    $bundlePath = $env:VP_BUNDLE
    $scoringPaused = ($env:VP_SCORING_PAUSED -eq "1") -or (-not (Test-Path $bundlePath))
    [string[]]$workerArgs = if ($scoringPaused) {
        @("-m", "vitrapulse.service", "worker", "--paused")
    } else {
        @("-m", "vitrapulse.service", "worker")
    }
    [string[]]$apiArgs = @(
        "-m", "uvicorn", "vitrapulse.service.api:create_app",
        "--factory", "--no-access-log",
        "--host", "127.0.0.1", "--port", "$webPort"
    )

    $workerProc = $null
    $apiProc    = $null
    try {
        # Launch background worker and API server directly with inherited env
        $workerProc = Start-Process -FilePath $python -ArgumentList $workerArgs -WorkingDirectory $ROOT -NoNewWindow -PassThru
        $apiProc    = Start-Process -FilePath $python -ArgumentList $apiArgs    -WorkingDirectory $ROOT -NoNewWindow -PassThru

        # Wait briefly for the API socket before announcing the URL
        $ready = $false
        for ($i = 0; $i -lt 150; $i++) {
            if ($workerProc.HasExited -or $apiProc.HasExited) {
                throw "Worker or API exited during startup."
            }
            $probe = [System.Net.Sockets.TcpClient]::new()
            try {
                $task = $probe.ConnectAsync([System.Net.IPAddress]::Loopback, $webPort)
                if ($task.Wait(100) -and $probe.Connected) {
                    $ready = $true
                    break
                }
            } catch {
            } finally {
                $probe.Dispose()
            }
            Start-Sleep -Milliseconds 100
        }
        if (-not $ready) {
            throw "Timed out waiting for API server on 127.0.0.1:$webPort."
        }

        $scoringStatus = if ($scoringPaused) { "Scoring paused (no bundle)" } else { "Model: $bundlePath" }
        Write-Host ""
        Write-Host "==================================================================="
        Write-Host "  Open http://127.0.0.1:$webPort in your browser. $scoringStatus"
        if ($patient -and $patient.PSObject.Properties['password']) {
            Write-Host "  Patient : $($patient.email)  Password: $($patient.password)"
        } elseif ($patient) {
            Write-Host "  Patient : use your existing email and password."
        } else {
            Write-Host "  Default patient account was deleted. Register a new account if needed."
        }
        if ($doctor -and $doctor.PSObject.Properties['password']) {
            Write-Host "  Doctor  : $($doctor.email)  Password: $($doctor.password)"
        } elseif ($doctor) {
            Write-Host "  Doctor  : use your existing email and password."
        } else {
            Write-Host "  Default doctor account was deleted. Register a new account if needed."
        }
        Write-Host "  Press Ctrl+C to stop. Accounts and recordings are saved."
        Write-Host "==================================================================="

        # Keep running until a process exits or the user interrupts
        while ($true) {
            if ($workerProc.HasExited -or $apiProc.HasExited) {
                Write-Host "Worker or API exited."
                break
            }
            Start-Sleep -Milliseconds 500
        }
    } finally {
        if ($workerProc -and -not $workerProc.HasExited) {
            Stop-Process -Id $workerProc.Id -Force -ErrorAction SilentlyContinue
        }
        if ($apiProc -and -not $apiProc.HasExited) {
            Stop-Process -Id $apiProc.Id -Force -ErrorAction SilentlyContinue
        }
        docker compose -p vitrapulse-local-demo down
    }
} finally {
    Pop-Location
}
