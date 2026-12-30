param(
    [ValidateSet("Validate", "Install", "ConfigureKey")]
    [string]$Mode = "Validate"
)

$ErrorActionPreference = "Stop"

$Root = Split-Path $PSScriptRoot -Parent
$Compose = Join-Path $Root "compose.instagram.yml"
$Container = "agent-reach-instagram"
$Image = "agent-reach:instagram-v2.0.3"
$SecretVolume = "agent-reach-instagram_instagram-secrets"

function Invoke-Docker {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    & docker @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw "Docker operation failed with exit code $LASTEXITCODE."
    }
}

Push-Location $Root

try {
    Write-Host "Agent Reach Instagram Analyzer V2.0.3"
    Write-Host "Mode: $Mode"

    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw "Docker CLI not found. Install Docker Desktop."
    }

    $required = @(
        "Dockerfile",
        ".dockerignore",
        "compose.instagram.yml",
        "requirements-instagram.txt",
        "config/claude-desktop.example.json",
        "custom_integration/audio_processor.py",
        "custom_integration/frame_processor.py",
        "custom_integration/image_optimizer.py",
        "custom_integration/instagram_analyzer.py",
        "custom_integration/instagram_analyzer_v2.py",
        "custom_integration/mcp_server.py",
        "custom_integration/vision_analyzer.py",
        "custom_integration/vision_reliability.py"
    )

    foreach ($file in $required) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            throw "Missing required file: $file"
        }
    }

    Invoke-Docker -Arguments @(
        "version", "--format", "{{.Server.Version}}"
    )

    Invoke-Docker -Arguments @(
        "compose", "version"
    )

    Invoke-Docker -Arguments @(
        "compose", "-f", $Compose, "config", "--quiet"
    )

    Write-Host "[PASS] Prerequisites validated."

    if ($Mode -eq "Validate") {
        Write-Host "Validation only. No installation performed."
        return
    }

    if ($Mode -eq "Install") {

        Write-Host "Building isolated Instagram environment..."

        Invoke-Docker -Arguments @(
            "compose", "-f", $Compose, "build"
        )

        Invoke-Docker -Arguments @(
            "compose", "-f", $Compose, "up", "-d"
        )

        Write-Host "Preparing Instagram channel..."

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "agent-reach", "add", "instagram"
        )

        Write-Host "Installing OpenCLI 2.2.0..."

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "npm", "install", "-g",
            "--prefix",
            "/root/.agent-reach/tools/npm-global",
            "@jackwener/opencli@2.2.0"
        )

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "/root/.agent-reach/tools/npm-global/bin/opencli",
            "--version"
        )

        Write-Host "Initializing browser..."

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "agent-reach", "browser", "setup"
        )

        Write-Host "Downloading Whisper models..."

        $modelCode = "from faster_whisper.utils import download_model; [print(download_model(m, cache_dir='/app/models/whisper')) for m in ('base','small')]"

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "python", "-B", "-c", $modelCode
        )

        Write-Host "Verifying offline model availability..."

        $verifyCode = "from faster_whisper.utils import download_model; [print(download_model(m, cache_dir='/app/models/whisper', local_files_only=True)) for m in ('base','small')]"

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "python", "-B", "-c", $verifyCode
        )

        Invoke-Docker -Arguments @(
            "exec", $Container,
            "python", "-m", "pip", "check"
        )

        Write-Host "[PASS] Base environment initialized."
        Write-Host "Next: configure the API key and log in to Instagram."
        Write-Host "See the integration README for authentication."
    }

    if ($Mode -eq "ConfigureKey") {

        Invoke-Docker -Arguments @(
            "volume", "inspect", $SecretVolume,
            "--format", "{{.Name}}"
        )

        Invoke-Docker -Arguments @(
            "image", "inspect", $Image,
            "--format", "{{.Id}}"
        )

        $secureKey = Read-Host `
            "Enter your FreeLLMAPI API key" -AsSecureString

        $pointer = [IntPtr]::Zero

        try {
            $pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR(
                $secureKey
            )

            $plainKey = [Runtime.InteropServices.Marshal]::PtrToStringBSTR(
                $pointer
            )

            if (
                [string]::IsNullOrWhiteSpace($plainKey) -or
                $plainKey -match '\s' -or
                $plainKey -match '[^\x21-\x7E]'
            ) {
                throw "Invalid API key format."
            }

            $writeCode = "import os,sys; from pathlib import Path; k=sys.stdin.read().strip(); assert k and not any(c.isspace() for c in k); os.umask(0o077); p=Path('/secrets/freellmapi_api_key'); t=p.with_suffix('.tmp'); t.write_text(k,encoding='utf-8'); t.chmod(0o600); t.replace(p)"

            $plainKey | & docker run --rm -i `
                --network none `
                --mount "type=volume,source=$SecretVolume,target=/secrets" `
                --entrypoint python `
                $Image -B -c $writeCode

            if ($LASTEXITCODE -ne 0) {
                throw "Credential provisioning failed."
            }

            Write-Host "[PASS] Credential stored in Docker secret volume."
        }
        finally {
            Remove-Variable plainKey -ErrorAction SilentlyContinue

            if ($pointer -ne [IntPtr]::Zero) {
                [Runtime.InteropServices.Marshal]::ZeroFreeBSTR(
                    $pointer
                )
            }

            $secureKey.Dispose()
        }
    }
}
finally {
    Pop-Location
}
