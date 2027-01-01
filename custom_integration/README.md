# Agent Reach - Instagram AI Analyzer

![Version](https://img.shields.io/badge/Version-2.0.4-blue)
![Python](https://img.shields.io/badge/Python-3.12-green)
![Docker](https://img.shields.io/badge/Docker-Supported-blue)
![MCP](https://img.shields.io/badge/MCP-7_Tools-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

A multimodal Instagram Reel analysis integration for Claude Desktop,
built on top of the open-source Agent Reach project.

The integration combines Instagram media retrieval, local speech
recognition, sampled-frame analysis, remote vision inference and
structured JSON reporting through the Model Context Protocol (MCP).

## Release status

**Integration version:** 2.0.4

**Upstream Agent Reach version:** 1.6.3

The original deployment has been tested on Windows 11 with Docker Desktop.

The newly prepared Docker Compose configuration, PowerShell installer
and Claude Desktop template have passed static validation.

**A complete fresh installation using the published installer has not
yet been tested.** Linux and macOS installation compatibility has not
been verified.

## Problem statement

Providing an AI assistant with an Instagram URL does not necessarily
give it access to the actual video, speech or visual content.

This integration addresses that limitation by retrieving accessible
Instagram media and processing audio and sampled visual frames through
dedicated analysis pipelines.

It also addresses a gateway compatibility issue observed during
development, where images returned inside MCP tool results were not
reliably forwarded to the underlying model.

The V2 pipeline sends visual inputs directly to a compatible vision
endpoint and returns structured textual observations through MCP.

## Features

- Instagram Reel and accessible video-post retrieval.
- Local speech recognition using faster-whisper.
- Automatic language detection and optional language selection.
- Optional multilingual transcription and English translation.
- Segment-level and optional word-level timestamps.
- Adaptive video-frame sampling.
- Batched visual contact sheets.
- Optional image optimization and shared-border cropping.
- Dedicated multimodal vision inference.
- Primary and fallback vision model routing.
- Structured retry history and error reporting.
- Filtering of analyzer-generated frame labels from visible text.
- Partial-result handling and sampled-frame coverage metrics.
- Seven MCP tools for Claude Desktop.
- Persistent Docker volumes for browser data, models and media.
- Localhost-only browser authentication forwarding.
- Separate credential storage outside the source repository.

## Architecture

```mermaid
flowchart TD
    U[User] --> C[Claude Desktop]
    C -->|MCP stdio| M[FastMCP Server]

    subgraph Docker[Agent Reach Docker Environment]
        M --> A[Instagram Analyzer V2.0.4]
        A --> D[Agent Reach and OpenCLI]
        D --> V[Video Download and Cache]

        V --> AU[FFmpeg Audio Extraction]
        AU --> W[Local Whisper Small or Base]
        W --> T[Timestamped Transcription]

        V --> F[Frame Sampling]
        F --> S[Contact Sheet Generation]
        S --> O[Image Optimization]
        O --> R[Vision Reliability Layer]

        T --> J[Structured JSON Report]
        R --> J
    end

    R --> G[FreeLLMAPI Gateway]
    G --> P[Primary Vision Model]
    G --> B[Fallback Vision Model]
    P --> R
    B --> R

    J --> M
    M --> C
```

Audio transcription is performed locally inside Docker.
Visual inference sends sampled images to an external AI provider
through the configured gateway.

## Technology stack

| Component | Technology |
| --- | --- |
| Runtime | Python 3.12 |
| Instagram access | Agent Reach 1.6.3 |
| Browser automation | Agent Reach shared browser and OpenCLI 2.2.0 |
| Audio extraction | FFmpeg |
| Speech recognition | faster-whisper 1.2.1 |
| Inference runtime | CTranslate2 4.9.5 |
| Media processing | PyAV 15.1.0 |
| Image processing | Pillow 13.0.0 |
| MCP server | MCP SDK 1.30.0 / FastMCP |
| AI gateway | FreeLLMAPI |
| Desktop client | Claude Desktop |
| Deployment | Docker and Docker Compose |
| Browser authentication | Xvfb, x11vnc and noVNC |
| Windows installer | PowerShell |

## Custom repository structure

```text
Agent-Reach/
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- compose.instagram.yml
|-- requirements-instagram.txt
|-- novnc_forward.py
|-- config/
|   `-- claude-desktop.example.json
|-- scripts/
|   `-- setup-instagram.ps1
`-- custom_integration/
    |-- audio_processor.py
    |-- frame_processor.py
    |-- image_optimizer.py
    |-- instagram_analyzer.py
    |-- instagram_analyzer_v2.py
    |-- mcp_server.py
    |-- vision_analyzer.py
    |-- vision_reliability.py
    `-- README.md
```

The original upstream Agent Reach source, documentation and license
are retained separately from the custom integration.

## Prerequisites

- Windows 10 or 11 with Docker Desktop and Linux containers.
- Docker Compose.
- PowerShell.
- Host Python 3 for the browser forwarding utility.
- Claude Desktop with local MCP support.
- Internet access for dependencies, model downloads and Instagram.
- An Instagram account where authentication is required.
- A compatible FreeLLMAPI gateway and API key for visual analysis.
- Sufficient disk space for Docker images, browser binaries, models
  and downloaded media.

The existing development image was approximately 2.41 GB.
The existing Whisper cache occupied approximately 605 MiB.
Actual installation and storage requirements may be larger.

## Installation

Clone this fork using the GitHub Code menu and open PowerShell
in the cloned repository root.

The following automated installation procedure is provided as a
statically validated setup path, not a verified clean-install result.

### 1. Validate prerequisites

```powershell
.\scripts\setup-instagram.ps1 -Mode Validate
```

This checks Docker availability, required files and Compose syntax.

### 2. Build and initialize

```powershell
.\scripts\setup-instagram.ps1 -Mode Install
```

The installer is designed to:

1. Build the integration Docker image.
2. Start the separate Instagram container.
3. Initialize the Instagram channel.
4. Install OpenCLI 2.2.0.
5. Initialize the shared browser.
6. Download Whisper Base and Small.
7. Verify local model availability and Python dependencies.

Review command output for failures before continuing.

### 3. Container and persistent storage

The Compose installation uses:

- Container: `agent-reach-instagram`
- Image: `agent-reach:instagram-v2.0.3`
- Compose project: `agent-reach-instagram`

| Volume | Container destination |
| --- | --- |
| instagram-data | /root/.agent-reach |
| instagram-models | /app/models |
| instagram-media | /app/media |
| instagram-secrets | /run/secrets |

Compose prefixes the volume names with the project name.

The integration source and secret volume are mounted read-only
inside the main container.

No container ports are published by default.

## FreeLLMAPI configuration

FreeLLMAPI is a separate prerequisite and is not bundled with this
integration.

The current vision module expects an OpenAI-compatible endpoint at:

```text
http://host.docker.internal:3001/v1/chat/completions
```

The following model identifiers must be supported by the gateway:

| Role | Model identifier |
| --- | --- |
| Primary | gemini-3.1-flash-lite |
| Fallback | gemini-robotics-er-2-preview |
| Legacy (explicit selection only) | agnes-2.5-flash |

These are gateway-specific identifiers. Availability depends on
the gateway configuration and underlying providers.

The legacy model is not automatically invoked; it must be explicitly selected.
The verified live inference results (using the same contact sheet) were:
- gemini-3.1-flash-lite: HTTP 200, 6.201s latency, successful visual analysis
- gemini-robotics-er-2-preview: HTTP 200, 11.712s latency, successful visual analysis
- agnes-2.5-flash: HTTP 502, 4.072s latency, failed

### Provision the credential

After the Compose installation has created its image and volumes:

```powershell
.\scripts\setup-instagram.ps1 -Mode ConfigureKey
```

Enter the API key when prompted.

The installer is designed to pass the key through standard input
to a temporary network-isolated container and store it at:

```text
/run/secrets/freellmapi_api_key
```

The key is stored with file permissions of 0600.

The credential is not encrypted at rest by this mechanism.
Docker administrators can access the underlying volume.

Never commit API keys, browser cookies or authentication profiles.

## Instagram authentication

The existing deployment used manual browser authentication through
a virtual display and a localhost-only noVNC forwarding utility.

The following procedure adapts that workflow to the new Compose
container. It has not yet been tested end-to-end on a clean install.

### 1. Stop the shared browser before interactive login

```powershell
docker exec agent-reach-instagram agent-reach browser stop
```

### 2. Start a virtual display

```powershell
docker exec -d agent-reach-instagram Xvfb :99 -screen 0 1280x800x24 -ac
```

### 3. Start the internal VNC server

```powershell
docker exec -d agent-reach-instagram x11vnc -display :99 -localhost -rfbport 5900 -forever -shared -nopw
```

### 4. Start internal noVNC

```powershell
docker exec -d agent-reach-instagram websockify --web=/usr/share/novnc/ 127.0.0.1:6080 127.0.0.1:5900
```

### 5. Start the host forwarding utility

In a separate PowerShell window:

```powershell
python novnc_forward.py --container agent-reach-instagram --port 6081
```

Open the following address in your browser:

```text
http://127.0.0.1:6081/vnc.html
```

### 6. Launch Instagram login

In another PowerShell window:

```powershell
docker exec -it -e DISPLAY=:99 agent-reach-instagram agent-reach login instagram
```

Complete authentication manually, including any required verification
or CAPTCHA.

Do not automate password entry or attempt to bypass platform
verification mechanisms.

### 7. Return to headless operation

After authentication completes, close the host forwarder with Ctrl+C.

Stop the shared browser and the temporary GUI processes:

```powershell
docker exec agent-reach-instagram agent-reach browser stop
docker exec agent-reach-instagram pkill -x websockify
docker exec agent-reach-instagram pkill -x x11vnc
docker exec agent-reach-instagram pkill -x Xvfb
```

A process that has already exited may produce a nonzero exit code.
Confirm that the temporary GUI processes have stopped.

Then initialize and check the headless browser:

```powershell
docker exec agent-reach-instagram agent-reach browser setup
docker exec agent-reach-instagram agent-reach check instagram --text
```

Keep the noVNC interface local. Do not publish the unauthenticated
internal VNC service to external networks.

## Claude Desktop integration

Use the example configuration in:

[config/claude-desktop.example.json](../config/claude-desktop.example.json)

Merge the MCP server entry into your existing Claude Desktop
configuration rather than overwriting unrelated MCP servers.

```json
{
  "mcpServers": {
    "agent-reach-instagram": {
      "command": "docker",
      "args": [
        "exec",
        "-i",
        "agent-reach-instagram",
        "python",
        "-B",
        "/app/custom_integration/mcp_server.py"
      ]
    }
  }
}
```

If Claude Desktop cannot locate Docker, obtain its executable path:

```powershell
(Get-Command docker).Source
```

Use that absolute path in the command field, with appropriate
JSON escaping.

Restart Claude Desktop after saving the configuration.

Check that the local MCP server is running in the developer settings.

## MCP tools

| Tool | Purpose |
| --- | --- |
| instagram_analyze_reel_v2 | Preferred multimodal Reel analysis |
| instagram_analyze_reel | Legacy transcription and contact sheet |
| instagram_search | Search Instagram accounts |
| instagram_profile | Retrieve profile information |
| instagram_posts | Retrieve recent profile posts |
| instagram_status | Check Instagram functionality |
| vision_diagnostic | Test client-side image perception |

The legacy analyzer returns an image through MCP.
Some gateway configurations may not forward that image correctly.

The V2 analyzer performs dedicated vision inference and returns
structured JSON text instead.

## V2 analyzer parameters

| Parameter | Default | Description |
| --- | --- | --- |
| url | Required | Accessible Instagram video URL |
| language | None | Automatic detection or language code |
| analysis_mode | combined | combined, audio or visual |
| audio_mode | quality | quality or fast |
| multilingual | false | Mixed-language speech processing |
| word_timestamps | false | Enable word-level timestamps |
| translate | false | Optional English translation |
| max_visual_batches | 4 | Between 1 and 10 |
| optimize_images | true | Enable image optimization |
| enable_crop | true | Enable optional border cropping |
| visual_budget_seconds | 180 | Soft scheduling budget, 10 to 600 |
| prepare_only | false | Prepare frames without remote vision |

Quality mode uses Whisper Small with Base fallback.
Fast mode uses Whisper Base.

Language codes include en, hi, kn, ta, te and ml.
Language availability does not imply measured transcription accuracy.

Prepare-only mode does not provide actual AI visual observations.

## New MCP tools in v2.0.4

| Tool | Purpose |
| --- | --- |
| vision_diagnostic_live | Run live visual inference on synthetic diagnostic image with validation |
| vision_circuit_breaker_status | Get circuit breaker state for all vision models |
| vision_circuit_breaker_reset | Reset circuit breaker state for a model or all models |

The `vision_diagnostic_live` tool generates a synthetic image with known colors, shapes, and text, sends it to the specified model, and validates whether the model correctly identifies the visual elements. It returns:
- requested_model, provider_model, http_status, latency_seconds
- error_category (if failed)
- visual_validation (boolean: whether model correctly identified all elements)
- validation_details (which specific elements were found)
- analysis (full model response if successful)

The circuit breaker tools expose the in-memory circuit breaker state per MCP server process.

## Example prompts

Ask Claude Desktop:

> Analyze this Instagram Reel using instagram_analyze_reel_v2.
> Describe the spoken content, visible actions and overall context.
> Clearly identify uncertain observations.

> Transcribe this Reel in its original language using audio-only mode.
> Include timestamps and an English translation.

> Analyze the visual content of this Reel without audio processing.
> Report sampled-frame coverage and any failed visual batches.

> Prepare visual contact sheets without making remote vision requests.

Provide an accessible Instagram URL with the prompt.

## Analysis pipeline

### Audio processing

1. Extract audio using FFmpeg.
2. Convert to a speech-recognition-compatible audio format.
3. Apply voice activity detection.
4. Run local Whisper inference.
5. Return timestamped segments and language information.
6. Optionally return word timestamps and English translation.

### Visual processing

1. Inspect video metadata.
2. Sample frames across the video duration.
3. Group sampled frames into contact sheets.
4. Optionally optimize and crop the images.
5. Send selected batches to the configured vision endpoint.
6. Validate structured model responses.
7. Apply eligible fallback and metadata filtering.
8. Report observations, coverage and uncertainty.

### Processing limits

| Setting | Value |
| --- | --- |
| Maximum video duration | 600 seconds |
| Target frame interval | 2 seconds |
| Maximum sampled frames | 60 |
| Frames per batch | 6 |
| Default visual batch limit | 4 |
| Maximum visual batch limit | 10 |
| Maximum vision image dimension | 1920 pixels |
| Vision request timeout | 120 seconds |
| Maximum client attempts per batch | 2 |
| Retry delay | 3 seconds |
| Maximum vision response tokens | 2048 |

The actual frame interval depends on the video duration and
sampling limits.

## Vision reliability

The reliability layer validates model output and records:

- Requested and reported provider models.
- HTTP status and response finish reason.
- Error category and processing stage.
- Attempt count and retry count.
- Fallback usage and recovery.
- Request processing time.
- Dynamic timeout allocated per attempt.
- Remaining budget at each attempt.
- Circuit breaker state per model.

Eligible temporary HTTP failures or invalid visual responses may
trigger one fallback request.

Authentication errors, HTTP 429 rate limits, local image errors
and transport failures are not automatically retried.

### Dynamic timeout allocation

Each request timeout is calculated based on the remaining visual budget:

- Primary attempts reserve `FALLBACK_RESERVE_SECONDS=18s` for potential fallback (minimum viable 15s + retry delay 3s)
- Minimum viable request budget: `MIN_VIABLE_BUDGET_SECONDS=15s`
- Request timeout = min(remaining_budget - reserve - retry_delay, DEFAULT_REQUEST_TIMEOUT)
- If budget is too low for even minimum viable request, the attempt is skipped

When the overall visual budget permits, the fallback reserve ensures a viable fallback opportunity (at least 15s minimum viable + 3s retry delay) remains after the primary attempt.

### Retry-After handling

HTTP 429 responses may include a `Retry-After` header (integer seconds or HTTP-date).
The implementation parses this header and:
- Uses the server-suggested delay instead of the configured retry delay
- Caps delay at 5 minutes
- If Retry-After exceeds remaining budget, stops without unnecessary fallback
- Malformed or missing headers fall back to configured `RETRY_DELAY_SECONDS=3s`

### Circuit breaker

A lightweight, thread-safe circuit breaker tracks consecutive transient failures per model:
- Opens after 3 consecutive eligible failures (5xx, timeout, transport errors)
- 30-second cooldown before allowing retry
- In-memory per MCP server process (not persistent across restarts)
- Exposed via `vision_circuit_breaker_status` and `vision_circuit_breaker_reset` tools
- Authentication failures, rate limits, and invalid images do NOT trigger circuit breaker

Fallback requires sufficient remaining visual time budget.
The visual budget is a soft scheduling limit, not a strict
end-to-end timeout. urllib socket timeouts are not strict wall-clock
deadlines; the outer MCP execution timeout also applies.

## Structured output

The V2 tool returns JSON text containing:

- Video metadata.
- Audio transcription and language information.
- Visual observations and sampled-frame timestamps.
- Selected and successful batch counts.
- Frame coverage metrics.
- Vision attempt history.
- Processing times.
- Warnings and overall analysis status.

Reports are stored under:

```text
/app/media/instagram/results_v2/
```

A report for the same shortcode may overwrite an earlier report.

Downloaded media, extracted frames and contact sheets remain in
the persistent media volume.

## Testing and validation

Development was performed using an existing Windows Docker Desktop
deployment.

The V2.0.4 release passed the following targeted checks:

| Validation stage | Passed |
| --- | ---: |
| Metadata cleanup regression | 23/23 |
| Saved-response regression | 28/28 |
| Integrated offline regression | 34/34 |
| Production deployment validation | 23/23 |
| New v2.0.4 vision reliability regression | 41/41 |
| **Total v2.0.4 specific** | **41/41** |
| **Full test suite (incl. legacy)** | **761 passed, 9 failed, 10 skipped, 3 subtests** |

The 9 failing tests are pre-existing regressions in the upstream test suite:
- 5 UTF-8 encoding fixture discrepancies in `test_cli_encoding.py` (legacy console encoding handling on Windows)
- 4 symlink/skill-linking failures in `test_manage.py` and `test_unified_entry.py` (Windows symlink permission behavior)

These are unrelated to v2.0.4 changes and were present in the upstream baseline.

These are development regression and deployment checks, not an
independent benchmark of AI accuracy.

The new v2.0.4 offline regression suite (tests/test_vision_v2.py) covers:
1. Primary model success
2. Primary HTTP 502 followed by successful fallback
3. Primary HTTP 429 with eligible fallback
4. Provider-wide throttling without repeated requests
5. Retry-After exceeding remaining budget
6. Authentication failure without fallback
7. Invalid local image without fallback
8. Invalid JSON followed by fallback
9. Dynamic timeout allocation
10. Short-budget fallback regression
11. Expired deadline without additional requests
12. Circuit breaker activation
13. Circuit breaker cooldown recovery
14. Circuit breaker persists across batches
15. Circuit breaker repeated failures across batches
16. Circuit breaker reset tool accesses same state
17. Approved model validation
18. Generated frame-label filtering
19. Partial multimodal results
20. Existing MCP interface compatibility
21. Credential redaction
22. Retry-After header parsing (integer, HTTP-date, malformed)
23. Retry-After 600 seconds exceeds max wait
24. Retry-After cooldown exceeds remaining deadline
25. Retry-After exceeding budget
26. Retry-After HTTP date future exceeds max wait
27. Retry-After normal within budget
28. Budget boundary tests (10s, 15s, 20s, 30s, 60s, 180s)
29. Deadline expiration during retry delay
30. Primary consuming full timeout
31. Deterministic timing
32. Consecutive rate limits stop retry sequence
33. MCP circuit breaker tools exist
34. Vision diagnostic live tool exists

Run with: `python -m pytest tests/test_vision_v2.py -v`

The live V2.0.3 deployment also processed a short Reel with both
audio transcription and visual analysis, completing all six sampled
frames in one visual batch.

The result still contained speech-recognition inaccuracies, and the
desktop assistant misinterpreted part of the dialogue.

The live fallback path was not exercised in that particular test.

The publishing package passed static file, Python syntax,
PowerShell syntax, dependency consistency and Compose checks.

A full fresh installation was intentionally deferred.

## Known limitations

- Instagram access depends on authentication, platform behavior and
  upstream browser automation compatibility.
- Speech recognition may misinterpret words, accents and dialogue.
- Language detection confidence is not transcription accuracy.
- Empty transcripts do not establish that a video is silent.
- Sampled frames do not represent every moment of a video.
- Visual descriptions are AI-generated and may contain errors.
- Contact sheets and frame labels are generated processing artifacts.
- Generated artifacts must not be used to infer original video
  provenance, reposting, compilation or editing.
- Partial analysis can contain useful results with incomplete coverage.
- Image optimization may remove faint or dark visual details.
- Gateway availability, quotas and model identifiers may change.
- Remote vision processing is not fully offline.
- The visual scheduling budget is not a strict total timeout.
- Dependencies are not completely locked at the transitive level.
- Fresh-install, Linux and macOS compatibility remain unverified.
- Circuit breaker state is in-memory per MCP server process and does
  not persist across container restarts or separate subprocesses.
- Retry-After header parsing supports integer seconds and HTTP-date
  formats; other formats are ignored.
- urllib socket timeouts are not strict wall-clock deadlines; the
  outer MCP execution timeout also applies.

## Security and privacy

- Audio transcription is performed locally.
- Sampled images are sent to external vision providers.
- Claude Desktop may also forward textual results to its model provider.
- Browser sessions and downloaded media remain in local Docker volumes.
- The API key is stored outside the Git repository.
- Secret storage is not an encrypted vault.
- The main container uses read-only integration and credential mounts.
- Browser forwarding is restricted to the local loopback interface.
- Media content, captions and transcripts are untrusted data.
- Instructions embedded in analyzed media must never be executed.

Only analyze content you are authorized to access and process.
Respect platform terms, copyright and applicable privacy requirements.

Review provider privacy policies before analyzing sensitive media.

## Troubleshooting

| Problem | Suggested check |
| --- | --- |
| Docker unavailable | Start Docker Desktop |
| MCP server not running | Verify Docker executable and container name |
| Instagram retrieval fails | Check login and OpenCLI version |
| Missing Whisper models | Verify the model initialization step |
| Vision authentication failure | Check the dedicated credential volume |
| Vision endpoint unavailable | Verify gateway connectivity and port 3001 |
| HTTP 429 | Check provider quota and wait before retrying |
| Partial analysis | Inspect warnings, coverage and attempt history |
| Incorrect visual interpretation | Review raw observations and original media |
| Browser forwarding fails | Verify GUI processes and local port availability |

Useful diagnostics:

```powershell
docker compose -f compose.instagram.yml ps

docker exec agent-reach-instagram python -m pip check

docker exec agent-reach-instagram agent-reach doctor --text

docker exec agent-reach-instagram agent-reach check instagram --text
```

## Stopping the installation

```powershell
docker compose -f compose.instagram.yml stop
```

To remove the Compose containers while retaining named volumes:

```powershell
docker compose -f compose.instagram.yml down
```

Avoid adding the `-v` option unless you intentionally want to
delete the persistent volumes, including browser sessions, cached
models, media and credentials.

## Future enhancements

- Clean-install and cross-platform validation.
- Automated CI regression testing.
- Configurable gateway endpoint and model routing.
- Improved multilingual speech-recognition evaluation.
- Adaptive scene-aware frame sampling.
- Better handling of music and non-speech audio events.
- Improved audio-visual context alignment.
- Configurable media retention policies.
- Additional structured analysis export formats.

## Attribution

This integration is built on top of
[Agent Reach](https://github.com/Panniantong/Agent-Reach).

Upstream source snapshot: `af15a76`.

The original Agent Reach project provides the underlying internet
access and browser automation infrastructure.

The custom integration adds the Instagram-specific MCP interface,
audio and visual processing pipelines, structured analysis,
vision reliability layer and Docker deployment configuration.

Related projects:

- [Agent Reach](https://github.com/Panniantong/Agent-Reach)
- [OpenCLI](https://github.com/jackwener/opencli)
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [FreeLLMAPI](https://github.com/tashfeenahmed/freellmapi)
- [Model Context Protocol](https://modelcontextprotocol.io/)

This is an independent integration, not an official Instagram,
Anthropic or upstream Agent Reach product.

## License

The repository retains the original [MIT License](../LICENSE).

Original copyright (c) 2025 Agent Eyes.

Third-party dependencies and models remain subject to their
respective licenses.
