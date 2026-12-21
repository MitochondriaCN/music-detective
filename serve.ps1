param(
    [ValidateSet('start', 'stop', 'restart', 'status')]
    [string]$Action = 'start',
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Get-Listener {
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
}

function Show-Health {
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
        Write-Host ("Running: http://127.0.0.1:{0}  clf={1} threshold={2} device={3} layers={4}..{5}" -f $Port, $h.classifier, $h.default_threshold, $h.device, $h.layer_start, $h.layer_end)
        return $true
    } catch {
        return $false
    }
}

switch ($Action) {
    'status' {
        if (-not (Get-Listener)) {
            Write-Output "Stopped (port $Port free)"
            exit 1
        }
        if (-not (Show-Health)) {
            Write-Output "Port $Port is in use, but /health is not responding"
            exit 1
        }
    }
    'stop' {
        $listener = Get-Listener
        if (-not $listener) {
            Write-Output "Already stopped"
            exit 0
        }
        Stop-Process -Id $listener.OwningProcess -Force
        Start-Sleep -Milliseconds 800
        Write-Output ("Stopped (PID {0})" -f $listener.OwningProcess)
    }
    'restart' {
        $listener = Get-Listener
        if ($listener) {
            Stop-Process -Id $listener.OwningProcess -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 800
        }
        & $MyInvocation.MyCommand.Path -Action start -Port $Port
    }
    'start' {
        if (Get-Listener) {
            if (Show-Health) {
                exit 0
            }
            Write-Output "Port $Port is in use by another process"
            exit 1
        }
        Write-Output "Starting music-detective server on http://127.0.0.1:$Port (Ctrl+C to stop) ..."
        uv run python -m src.server --host 127.0.0.1 --port $Port
    }
}
