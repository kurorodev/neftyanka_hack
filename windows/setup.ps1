$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
$downloads = @{
    'webview2.exe' = 'https://go.microsoft.com/fwlink/?linkid=2124701'
    'vc_redist.x64.exe' = 'https://aka.ms/vc14/vc_redist.x64.exe'
}
foreach ($name in $downloads.Keys) {
    $file = "build\windows\$name"
    Invoke-WebRequest -Uri $downloads[$name] -OutFile $file
    $signature = Get-AuthenticodeSignature $file
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=Microsoft Corporation,') {
        throw "Unexpected publisher or invalid signature for $name"
    }
}
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /Qp windows\installer.iss
if ($LASTEXITCODE -ne 0) { throw 'Inno Setup failed' }
