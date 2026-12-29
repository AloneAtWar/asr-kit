# asr-kit

Convert local recordings to JSON transcripts, subtitles and plain text. The Python 3.10+
core has no third-party runtime dependencies. Each local recognizer runs in its own
Python process. The console command and `python -m asr_kit` share one interface.

**Audio privacy.** The default route can send a recording to `cloud-asr` when the
configured API key is present and local engines are unavailable or request fallback.
For local-only use, pass `--engine faster-whisper` or `--engine funasr`, or remove
`cloud-asr` from `routing.fallback_chain`. An explicit engine stays on that engine.
Installing backends, fetching uncached models and checking releases can still use the
network. `--no-update-check` controls release checks only.

## Install and transcribe

From a checkout, install the core with `uv tool install .` or `python -m pip install .`.
For development use `uv sync` and prefix commands with `uv run`, or install
`python -m pip install -e ".[dev]"`. The `yaml` extra enables full YAML parsing.
Put FFmpeg and ffprobe on PATH for language clips and duration probes.

```sh
asr-kit --version
asr-kit doctor --no-network --json
asr-kit setup --json
asr-kit setup --yes --backends faster-whisper --cpu
asr-kit models pull tiny
asr-kit transcribe interview.wav --model tiny --lang en --device cpu -o out -f json,srt,txt
```

The last command writes `out/interview.json`, `out/interview.srt` and
`out/interview.txt`. For an NVIDIA machine, `asr-kit setup --yes --cuda` provisions
both local backends. Run `asr-kit transcribe interview.wav --lang auto --json` to
let the router choose. Use `--no-update-check` for predictable offline runs with
already cached models.

### Runtime selection

| Engine | Default model | Runtime |
| --- | --- | --- |
| `faster-whisper` | `large-v3-turbo-ct2` | CTranslate2, CPU int8 or NVIDIA CUDA |
| `funasr` | `paraformer-zh` | PyTorch, CPU or NVIDIA CUDA |
| `cloud-asr` | `whisper-1` | Multipart upload to the configured transcription service |

The local installers prefer uv and Python 3.11. Without uv, installation uses the
host Python with `venv` and pip and warns when the version differs. The local
worker receives the core through `PYTHONPATH`. An importable backend in the core
interpreter is also usable in direct mode. An isolated installation takes priority.
Repair recreates the managed environment and preserves its accelerator by default.
Removing an environment leaves the shared model cache intact.

GPU jobs queue on a per-device lock. A zero lock timeout reports `GPU_LOCKED`
immediately when another job owns the device. CPU jobs skip GPU locking.
Faster-whisper defaults to CPU int8 with a batch size of one. You can override
both with `--device cpu --compute-type float32 --batch-size 2` when the backend
supports batching. On CUDA, faster-whisper uses free memory to choose precision
and batch size. If inference runs out of memory, the worker halves the batch
until it reaches one. With `--device auto`, CUDA library or memory failures
in faster-whisper and CUDA memory failures in FunASR can restart inference on
CPU. Check `runtime_meta` and `warnings` for
the actual device and reason. Explicit `--device cuda` disables that CPU retry.

### Language and fallback

1. An explicit engine selects only that engine. A named local model with automatic
   engine selection selects its catalog engine.
2. With an explicit language, the default route sends Chinese (including `zh-CN`,
   `zh-Hant` and `cmn`) to FunASR and other languages to faster-whisper.
3. With automatic language selection and one available engine, that engine handles
   detection. With both local engines, FFmpeg extracts up to 30 seconds of mono
   16 kHz audio to a temporary WAV. Detection tries faster-whisper `tiny` and then
   FunASR `sensevoice-small`. These models may download on first use. Missing
   FFmpeg or failed detection produces a warning and selects the default route.
4. The automatic route tries the language choice first and then unused entries in
   `routing.fallback_chain`. Unavailable engines are skipped. Only a fallbackable
   recognition error advances the chain. Configuration errors, authentication
   failures and transient errors such as `GPU_LOCKED` stop it. Cloud requests
   retry network failures, HTTP 429 and server errors with bounded backoff.

With `--model auto`, each engine uses its matching language route first, then
its matching default route, then its built-in model. This also applies to
explicit engines and fallback attempts. For example, setting
`routing.by_language.zh.model` to `sensevoice-small` changes the model used by
`--engine funasr --lang zh`. An explicit `--model` takes priority.

## CLI reference

`--config PATH`, `--json` and `--no-update-check` work before or after the
command, including between a group and its action. Run `asr-kit COMMAND --help`
for accepted arguments.

| Command | Purpose |
| --- | --- |
| `transcribe FILE` | Write selected formats and report their paths. |
| `backend list` | Show isolated, direct, missing and API modes, environment sizes and key presence. |
| `backend install NAME`, `backend repair NAME` | Use `--auto`, `--cuda` or `--cpu`, optionally `--python VERSION` and `--mirror INDEX`. |
| `backend uninstall NAME` | Remove a managed local environment. |
| `models list` | Include cache status, approximate sizes and VRAM estimates. Filter with `--installed` or `--engine NAME`. |
| `models info MODEL`, `models pull MODEL` | Inspect a cache entry or fetch the primary and auxiliary repositories. Pull accepts `--mirror ENDPOINT`. |
| `models rm MODEL` | Remove the primary cached repository. Shared auxiliary repositories remain. |
| `doctor [--no-network]` | Show versions, paths, hardware, tools, GPU locks, backends, cache totals, routes, issues and release status. |
| `config show`, `config path` | Inspect effective settings or the selected file. |
| `config set KEY VALUE`, `config reset [KEY]` | Write one dotted key, remove an override or reset the whole selected file. |
| `update [--check] [--force]` | Display an upgrade plan or check a release. `--force` bypasses cached release data. |
| `update --yes` | Apply an available update using the detected installer. |
| `setup [--yes]` | Recommend or install missing local backends. Accepts `--backends CSV`, `--auto`, `--cpu`, `--cuda` and `--mirror INDEX`. |

### Transcription flags

| Group | Flags and behavior |
| --- | --- |
| Selection | `--lang CODE`, `--engine NAME`, `--model NAME` default to `auto`. |
| Hardware | `--device auto/cpu/cuda`, `--device-index N`, `--compute-type TYPE`, `--batch-size auto/N`, `--lock-timeout SECONDS` (default 600). |
| Recognition | `--beam-size N`, `--vad`, `--no-vad`, `--min-silence-duration-ms N`, `--prompt TEXT`, `--hotwords TEXT`. Support varies by engine. |
| Files | `-f/--format CSV` can repeat. Default `json,srt`. Also supports `vtt,txt`. `-o/--out-dir DIR` defaults to the source directory. `--output-stem NAME` replaces the source stem. |
| Progress | `--progress-file PATH` receives atomic JSON with `progress` from 0 to 1 and `segment_count` for local transcription. When duration is known, `current_seconds` and `total_seconds` show the position in the recording. Use a distinct path per job. |
| Models | `--mirror default/hf-mirror/modelscope` or a custom Hugging Face HTTP(S) endpoint. |
| Speakers | `--diarize`, `--diarize-backend NAME`, `--num-speakers N`, `--min-speakers N` and `--max-speakers N` require a plugin. `--no-speaker-prefix` hides labels in text and subtitles while preserving JSON. |

Existing output files with the chosen names are replaced atomically, one file at a
time. Use a unique output directory or stem for concurrent jobs on the same media.

## Configuration and storage

`ASR_KIT_HOME` overrides the storage root. Defaults are `%LOCALAPPDATA%\asr-kit`
on Windows or `$XDG_DATA_HOME/asr-kit` on POSIX, falling back to `~/.asr-kit`.
The root contains `envs/`, `models/`, `locks/` and `cache/update.json`.

Settings merge in increasing precedence from defaults, the first user file found
(`config.yaml`, `config.yml`, `config.json`), an explicit `--config` file,
`ASR_KIT_*` environment variables and CLI options. Examples include
`ASR_KIT_DEVICE=cpu` and `ASR_KIT_RETRY__MAX_ATTEMPTS=2`. The built-in reader
supports JSON and a YAML subset with nested mappings, scalars and scalar lists.
Without PyYAML, the writer stores JSON. Configuration edits target the explicit
file when given, otherwise the user file. Values accept JSON or plain strings.

```sh
asr-kit config set device cpu
asr-kit config set routing.fallback_chain '["faster-whisper","funasr"]'
asr-kit config set update.enabled false
asr-kit config reset device
```

The local model catalog includes `large-v3-turbo-ct2` (also `large-v3-turbo`),
`large-v3`, `medium`, `small`, `base`, `tiny`, `paraformer-zh` and
`sensevoice-small` (also `SenseVoiceSmall`). A custom `org/repo` or a
`model_aliases` mapping can specify a different repository. Example JSON config
for an alias and a cloud endpoint follows.

```json
{
  "model_aliases": {
    "meeting": {"engine": "faster-whisper", "repo_id": "org/repo", "source": "huggingface"}
  },
  "engines": {
    "cloud-asr": {
      "base_url": "https://api.openai.com/v1",
      "api_key_env": "OPENAI_API_KEY",
      "model": "whisper-1"
    }
  }
}
```

Supply the key through the named environment variable. Use a trusted HTTPS service.
The cloud backend posts the original media, optional language and prompt to
`<base_url>/audio/transcriptions` with `response_format=verbose_json`.
For local backends, the shared cache uses `models/huggingface/hub` and
`models/modelscope`. Backend package mirrors accept `tuna`, `aliyun` or a
custom PyPI-compatible URL. A model mirror and a package index serve different
purposes. Set `--mirror` on the relevant command.

## Agent contract

Use `--json` on commands. Parse one UTF-8 JSON object from stdout and read
diagnostics separately from stderr. Help and version are human-readable.
`command` includes the action for nested commands. `ok` indicates success,
`data` holds the command result, and `warnings` lists nonfatal issues.
`next_action` and `update_available` are optional. A transcribe result includes
the selected engine, model, route, attempts, timing, runtime metadata and a map
of output paths. Read the JSON output file for the full transcript.

```json
{"ok":true,"command":"models list","data":[],"warnings":[]}
```

Exit 0 means success. Exit 2 indicates a structured usage, configuration or
runtime error. Exit 1 indicates an unexpected exception. Inspect `error.code`,
`error.retryable`, `error.fallbackable`, `error.details` and
`error.suggested_action` before deciding what to do next.

```json
{
  "ok": false,
  "command": "transcribe",
  "error": {
    "type": "TransientError",
    "code": "GPU_LOCKED",
    "message": "GPU 0 is locked.",
    "retryable": true,
    "fallbackable": false,
    "suggested_action": "Wait for the current job, increase the lock timeout or use CPU.",
    "details": {"device_index": 0, "lock_path": "/data/locks/gpu-0.lock", "pid": 42, "waited_sec": 0.0}
  },
  "next_action": "Wait for the current job, increase the lock timeout or use CPU."
}
```

`setup --json` and setup with redirected stdin never prompt. Inspect
`data.missing` and `data.accelerator`, present the plan, and pass `--yes` only
after the user approves installing the missing packages.

### Transcript schema v1.0

```json
{
  "schema_version": "1.0",
  "language": "en",
  "detected_language": "en",
  "origin": "asr",
  "provider": "faster-whisper",
  "audio_duration_sec": 2.0,
  "segment_count": 1,
  "transcript_duration_sec": 1.5,
  "coverage_ratio": 0.75,
  "diarization": {"enabled": false, "backend": null, "speakers": []},
  "runtime_meta": {
    "engine": "faster-whisper", "model": "tiny", "repo_id": "Systran/faster-whisper-tiny",
    "actual_device": "cpu", "compute_type": "int8", "batch_size": 1, "batched": false,
    "runtime_mode": "isolated", "elapsed_sec": 1.0, "rtf": 0.5, "fallback_reason": null
  },
  "segments": [{"id": 1, "start_sec": 0.1, "end_sec": 1.5, "text": "Hello.", "speaker": null}]
}
```

Times are seconds. Transcript duration is the latest segment end, including gaps.
Coverage is the ratio to positive audio duration, rounded to four decimals.
It can exceed 1 when timing overruns the media. Unknown audio duration and
coverage use `null`. Each segment always carries `speaker`, possibly `null`.
`runtime_meta` varies by engine. Real-time factor (`rtf`) is elapsed inference
time divided by audio duration when available.

```python
from pathlib import Path
from asr_kit.formatters import write_outputs
from asr_kit.parsers import parse_srt_or_vtt

doc = parse_srt_or_vtt(Path("talk.srt").read_text(encoding="utf-8"), language="en")
write_outputs(doc, Path("out"), "talk", "json,vtt,txt")
```

### Update collaboration

The release check reads the latest stable release from `AloneAtWar/asr-kit` on
GitHub. A successful check is cached for 24 hours by default. The default network
timeout is 1.5 seconds. Offline, malformed or unavailable release information
leaves the command usable. `doctor --no-network` can reuse a fresh cache.
Disable passive checks with `ASR_KIT_NO_UPDATE_CHECK=1` or `update.enabled=false`.
Manual checks with `update --check --force`, upgrade previews and `update --yes`
still fetch release information. Pass `--no-update-check` to skip the check for
that invocation, including a forced check or upgrade.

When a transcribe or doctor envelope includes `update_available`, finish the
requested work and tell the user the `current` and `latest` versions. Offer
`release_url` and `upgrade_cmd`. Ask before upgrading. `asr-kit update --check
--force` refreshes the status. `asr-kit update` previews the command. Only
`asr-kit update --yes` executes it, and only for an available release. The
updater recognizes uv tool, pipx, pip and editable installs. For pip installs
from Git over HTTP or HTTPS, the upgrade uses the original repository.
Editable checkouts remain under the developer's control.

## v0.2 roadmap

Version 0.1 reserves speaker metadata and a diarizer plugin interface. The shipped
registry is empty. `--diarize` fails before inference with
`DIARIZATION_NOT_AVAILABLE` unless an application registers an available
plugin. Speaker turns are assigned by total overlap, with earliest turn breaking
ties. Built-in diarization backends are planned for v0.2.
