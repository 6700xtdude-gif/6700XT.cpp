# Taylormade build: MSVC (vcvars64) + CMake + Ninja (VS-bundled) + Windows SDK dxc.
param([ValidateSet('Release','Debug')][string]$Config = 'Release')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
if (-not $vs) { throw 'Visual Studio Build Tools not found (vswhere).' }
$dxc = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\dxc.exe" | Sort-Object FullName -Descending | Select-Object -First 1 -Expand FullName
if (-not $dxc) { throw 'dxc.exe not found in Windows SDK.' }
$cmd = "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && " +
       "cmake -S `"$root`" -B `"$root\build`" -G Ninja -DCMAKE_BUILD_TYPE=$Config -DDXC_EXE=`"$dxc`" && " +
       "cmake --build `"$root\build`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
Write-Output "Build OK -> $root\build\n22_probe.exe"
