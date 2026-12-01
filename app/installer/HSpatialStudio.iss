; H-Spatial Studio 윈도 설치 파일 (Inno Setup 6)
;   iscc /DAppVersion=0.2.0 /DSourceDir=..\..\dist\HSpatialStudio /DOutDir=..\..\dist /DIconFile=..\..\build\icon.ico HSpatialStudio.iss
; 사용자 폴더(%LOCALAPPDATA%\Programs)에 설치 — 관리자 권한 없이 설치·삭제, 엔진 폴더에 쓰기 가능

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif


[Setup]
AppId={{6C1C3A52-3B7E-4C55-9F0A-2E8D7B5A1F30}
AppName=H-Spatial Studio
AppVersion={#AppVersion}
AppVerName=H-Spatial Studio {#AppVersion}
AppPublisher=H-Spatial (Harang Drone)
AppPublisherURL=https://harangdrone.com
DefaultDirName={localappdata}\Programs\H-Spatial Studio
DefaultGroupName=H-Spatial Studio
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=HSpatialStudio-Setup-{#AppVersion}
ShowLanguageDialog=auto
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\HSpatialStudio.exe
Compression=lzma2/normal
LZMAUseSeparateProcess=yes
LZMADictionarySize=65536
SolidCompression=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
DiskSpanning=no

[Languages]
; 설치 화면은 윈도 언어에 맞춰(한국어 · 영어). 프로그램 화면 언어는 프로그램 위쪽 단추로 바꿈
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\H-Spatial Studio"; Filename: "{app}\HSpatialStudio.exe"
Name: "{group}\{cm:UninstallProgram,H-Spatial Studio}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\H-Spatial Studio"; Filename: "{app}\HSpatialStudio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\HSpatialStudio.exe"; Description: "{cm:LaunchProgram,H-Spatial Studio}"; Flags: nowait postinstall skipifsilent
