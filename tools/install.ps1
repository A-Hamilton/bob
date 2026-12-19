# Installs Bob on Windows. Bob is a 64-bit Linux program, so it runs in WSL; this script puts
# the binary inside WSL and adds `bob` commands on the Windows side that call it.
# Usage (PowerShell):  irm https://raw.githubusercontent.com/bndrwe/bob/main/tools/install.ps1 | iex
$ErrorActionPreference = 'Stop'
$url = if ($env:BOB_URL) { $env:BOB_URL } else { 'https://github.com/bndrwe/bob/releases/latest/download/bob-linux-x86_64' }
$skillUrl = 'https://raw.githubusercontent.com/bndrwe/bob/main/skills/bob/SKILL.md'

if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
    Write-Host 'Bob runs in WSL. Install it with: wsl --install   (then restart and run this again)'
    exit 1
}
wsl.exe -e true
if ($LASTEXITCODE -ne 0) {
    Write-Host 'WSL has no Linux distribution yet. Run: wsl --install -d Ubuntu   (then run this again)'
    exit 1
}

# Download on the Windows side, then copy into the WSL home folder.
$tmp = Join-Path $env:TEMP 'bob-linux-x86_64'
try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $tmp }
catch {
    # Until there is a release, the binary in the repo (dist/, built from main) is used instead.
    Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/bndrwe/bob/main/dist/bob-linux-x86_64' -OutFile $tmp
}
$wslTmp = (wsl.exe -e wslpath -a ($tmp -replace '\\', '/')).Trim()
wsl.exe -e sh -c "mkdir -p ~/.local/bin && cp '$wslTmp' ~/.local/bin/bob && chmod +x ~/.local/bin/bob"
Remove-Item $tmp

# `bob` for cmd and PowerShell, and for Git Bash (which Claude Code on Windows uses).
$bin = Join-Path $env:USERPROFILE '.local\bin'
New-Item -ItemType Directory -Force -Path $bin | Out-Null
Set-Content -Encoding ascii -Path (Join-Path $bin 'bob.cmd') -Value '@wsl.exe -e sh -c "exec ~/.local/bin/bob \"$@\"" bob %*'
Set-Content -Encoding ascii -Path (Join-Path $bin 'bob') -Value "#!/bin/sh`nexec wsl.exe -e sh -c 'exec ~/.local/bin/bob `"`$@`"' bob `"`$@`"`n"

$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (-not ($userPath -split ';' | Where-Object { $_ -eq $bin })) {
    [Environment]::SetEnvironmentVariable('Path', "$userPath;$bin", 'User')
    Write-Host "Added $bin to your PATH. Open a new terminal to use it."
}

# The agent skill (Claude Code reads %USERPROFILE%\.claude\skills).
$skillDir = Join-Path $env:USERPROFILE '.claude\skills\bob'
New-Item -ItemType Directory -Force -Path $skillDir | Out-Null
Invoke-WebRequest -UseBasicParsing -Uri $skillUrl -OutFile (Join-Path $skillDir 'SKILL.md')

& (Join-Path $bin 'bob.cmd') version
Write-Host 'Bob is installed. Use relative paths (or paths inside your current folder) when you call it.'
