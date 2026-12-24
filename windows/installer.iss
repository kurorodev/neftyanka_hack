[Setup]
AppId={{37B156E6-AC8E-4CC3-B061-A7835749025E}
AppName=Ось BIM
AppVersion={#OsBIMVersion}
VersionInfoVersion={#OsBIMVersion}.{#BuildNumber}
AppVerName=Ось BIM {#OsBIMVersion} (сборка {#BuildNumber})
DefaultDirName={autopf}\OsBIM
DefaultGroupName=Ось BIM
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
OutputDir=..\build\windows
OutputBaseFilename=OsBIM-Setup-x64
SetupIconFile=OsBIM.ico
UninstallDisplayIcon={app}\OsBIM.exe
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
#ifdef SIGNED_BUILD
SignTool=osbim
SignedUninstaller=yes
#endif

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: desktopicon; Description: "Создать ярлык на рабочем столе"

[Files]
Source: "..\build\windows\OsBIM\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\build\windows\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall nocompression
Source: "..\build\windows\webview2.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall nocompression; Check: NeedWebView

[Icons]
Name: "{group}\Ось BIM"; Filename: "{app}\OsBIM.exe"
Name: "{commondesktop}\Ось BIM"; Filename: "{app}\OsBIM.exe"; Tasks: desktopicon

[Run]
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; StatusMsg: "Установка Microsoft Visual C++…"; Flags: waituntilterminated
Filename: "{tmp}\webview2.exe"; Parameters: "/silent /install"; StatusMsg: "Установка Microsoft WebView2…"; Check: NeedWebView; Flags: waituntilterminated
Filename: "{app}\OsBIM.exe"; Description: "Открыть Ось BIM"; Flags: postinstall nowait skipifsilent

[Code]
function NeedWebView: Boolean;
var
  Version: String;
begin
  Result := not RegQueryStringValue(HKLM32, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version)
            or (Version = '') or (Version = '0.0.0.0');
end;
