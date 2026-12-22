[CmdletBinding()]
param(
    [Parameter(Mandatory, ParameterSetName='Signed')]
    [ValidatePattern('^[0-9A-Fa-f]{40}$')]
    [string]$CertificateThumbprint,

    [Parameter(Mandatory, ParameterSetName='Development')]
    [switch]$Unsigned
)

$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
$exe = Get-Item "build/windows/OsBIM/OsBIM.exe"
$version = '{0}.{1}.{2}' -f $exe.VersionInfo.FileMajorPart, $exe.VersionInfo.FileMinorPart, $exe.VersionInfo.FileBuildPart
$build = $exe.VersionInfo.FilePrivatePart
if (!$version -or !$build) { throw 'Rebuild the Windows launcher before packaging' }
$compilerArgs = @('/Qp', "/DOsBIMVersion=$version", "/DBuildNumber=$build")
if ($PSCmdlet.ParameterSetName -eq 'Signed') {
    $cert = Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert |
        Where-Object { $_.Thumbprint -eq $CertificateThumbprint -and $_.HasPrivateKey }
    if (!$cert -or !$cert.Verify()) { throw 'A trusted, valid code signing certificate is required' }
    $tool = (Get-Command signtool.exe -CommandType Application -ErrorAction Stop).Source
    $options = @('sign', '/sha1', $CertificateThumbprint, '/fd', 'SHA256',
                 '/tr', 'http://timestamp.digicert.com', '/td', 'SHA256')
    $app = 'build\windows\OsBIM\OsBIM.exe'
    & $tool @options $app
    if ($LASTEXITCODE -ne 0) { throw 'Application signing failed' }
    & $tool verify /pa /tw $app
    if ($LASTEXITCODE -ne 0) { throw 'Application signature verification failed' }

    # Let Inno sign its temporary executables and uninstaller as well as Setup.
    $compilerArgs += '/DSIGNED_BUILD'
    $compilerArgs += '/Sosbim=$q' + $tool + '$q ' + ($options -join ' ') + ' $f'
} else {
    Write-Warning 'Unsigned development build. Smart App Control may block it.'
}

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
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" @compilerArgs windows\installer.iss
if ($LASTEXITCODE -ne 0) { throw 'Inno Setup failed' }
if ($PSCmdlet.ParameterSetName -eq 'Signed') {
    & $tool verify /pa /tw 'build\windows\OsBIM-Setup-x64.exe'
    if ($LASTEXITCODE -ne 0) { throw 'Installer signature verification failed' }
}
