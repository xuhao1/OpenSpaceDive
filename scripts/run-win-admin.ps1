$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$principal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
$isAdmin = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)

if ($isAdmin) {
    Set-Location $repoRoot
    Write-Host "[OpenSpaceDive] Running as Administrator in $repoRoot" -ForegroundColor Green
    & npm.cmd run dev:desktop
} else {
    $argStr = "-NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    Start-Process -FilePath 'powershell.exe' -Verb RunAs -WorkingDirectory $repoRoot -WindowStyle Normal -ArgumentList $argStr
}
