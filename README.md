# asr-kit

Convert local recordings to JSON transcripts, subtitles and plain text. The Python 3.10+
core has no third-party runtime dependencies. Each local recognizer runs in its own
Python process. The console command and `python -m asr_kit` share one interface.

**Audio privacy.** The default route can send a recording to `cloud-asr` when the
configured API key is present and local engines are unavailable or request fallback.
For local-only use, pass `--engine faster-whisper` or `--engine funasr`. To configure
local fallback, run `asr-kit route fallback faster-whisper,funasr` and verify
that `asr-kit route show` lists no explicit cloud language routes.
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

In a terminal, asr-kit streams progress from backend installers, model downloads
and upgrades to stderr. This includes setup and first-time downloads during
transcription. It redacts credentials and keeps the last 256 KiB of streamed
diagnostics for errors. Redirect stderr or pass `--json` to disable live output.
The human transcription summary shows the actual device, elapsed seconds and
real-time factor (RTF) when available. An RTF of 0.5 means that processing took
half the recording's duration.

### Guided and automated setup

Run `asr-kit setup` in a terminal for a four-step wizard.

1. Review detected hardware and installed backends. Press Enter to install the
   missing selections, type backend names separated by commas, or enter `none`.
   The suggested accelerator is CUDA when an NVIDIA GPU is available and CPU
   otherwise. Existing environments are left in place.
2. Keep the current download preference or choose `default`, `huggingface`,
   `hf-mirror`, `modelscope` or a custom Hugging Face HTTP(S) URL.
3. Choose the Chinese and default models and whether cloud fallback is allowed.
   The wizard offers models for the backends you have or plan to install.
4. Review uncached default models. Press Enter to defer downloads or type
   `y` to fetch them, including any missing auxiliary repositories.

The wizard collects all answers before starting work. Ctrl-C or EOF at a prompt
cancels setup. It saves the selected settings together after the requested
installs and downloads succeed. A failed download can leave a successfully
installed backend in place. Running setup again skips that backend.

With `--json`, redirected stdin or redirected stdout, setup prints a plan.
Add `--yes` to apply it without prompting. For example, preview and then apply
a local setup with two smaller models.

```sh
asr-kit setup --json --zh-model sensevoice-small --default-model small --local-only --pull-models
asr-kit setup --yes --zh-model sensevoice-small --default-model small --local-only --pull-models
```

Use `--backends faster-whisper` to limit installation to one backend. The
`--zh-model` and `--default-model` flags infer the engine from each local model.
`--pull-models` fetches uncached Chinese and default models whose backends are
available after setup. It skips cloud models and downloads a shared repository
once. `--local-only` removes cloud fallback. An explicit cloud route still takes
priority. Review these with `asr-kit route show`.

### Model downloads and failover

`models pull`, `setup --pull-models` and first-time transcription use the same
download order. Transcription and language detection reuse a complete cached
model from either hub. If the model or a required auxiliary repository is
missing, asr-kit downloads the set before taking the GPU lock.

| `--mirror` | FunASR (`paraformer-zh` and `sensevoice-small`) | faster-whisper |
| --- | --- | --- |
| `default` | ModelScope → Hugging Face → hf-mirror | Hugging Face → hf-mirror |
| `modelscope` | ModelScope → Hugging Face → hf-mirror | hf-mirror → Hugging Face |
| `huggingface` or `hf` | Hugging Face → hf-mirror → ModelScope | Hugging Face → hf-mirror |
| `hf-mirror` | hf-mirror → Hugging Face → ModelScope | hf-mirror → Hugging Face |
| Custom HTTP(S) URL | Only that Hugging Face endpoint | Only that Hugging Face endpoint |

For Hugging Face-only models, `default`, `huggingface` and `hf` try an existing
`HF_ENDPOINT` first and skip duplicate endpoints. To restrict downloads to a
private mirror, pass its URL explicitly. A custom ModelScope-only model uses
ModelScope alone and rejects a Hugging Face URL. If an existing FunASR backend
lacks `huggingface-hub`, run `asr-kit backend repair funasr`.

```sh
asr-kit models path
asr-kit models pull paraformer-zh --mirror huggingface
asr-kit models pull sensevoice-small --mirror hf-mirror --json
asr-kit models info paraformer-zh
```

In a terminal, a failed download reports the cause and the next source to try.
Successful JSON pulls include `source_label`, `endpoint`, `attempts` and
`fallback_used`. If all sources fail, inspect `error.details.attempts` for
each repository, concise reason and redacted stderr tail. For example, a
504 from ModelScope can indicate a gateway or proxy issue. Check your proxy
rules for the affected host or choose another first source.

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

### Inspect and change routing

```sh
asr-kit route show
asr-kit route set zh-CN sensevoice-small
asr-kit route set default large-v3
asr-kit route set ja medium
asr-kit route fallback faster-whisper,funasr
asr-kit route show --json
```

`route set` normalizes language tags (`zh-CN` becomes `zh`, `en-US` becomes
`en`) and checks local models against the catalog and your aliases. Use
`default` for unmatched languages. An incompatible explicit engine produces
`MODEL_ENGINE_MISMATCH`. To deliberately route a language to a remote service,
use an explicit cloud engine, for example
`asr-kit route set en whisper-1 --engine cloud-asr`.

These commands edit the same settings shown by `asr-kit config show`. Pass
`--config PATH` to target a separate file. `route rm ja` removes the saved
Japanese rule. Removing a Chinese override restores the inherited Chinese
rule. Change `default` with `route set default MODEL` or clear all routing
overrides with `route reset`. Other configuration sections stay intact.

`route show` reports backend availability, local model readiness including
auxiliary repositories, the ordered fallback chain and the language detection
clip duration. Editing routes does not install or download anything.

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
| `models list` | Show installed models, available downloads and active language routes. Choose either `--installed` or `--available`, optionally with `--engine NAME`. |
| `models path` | Print the model cache directory. Add `--json` for the home and individual hub paths. |
| `models info MODEL`, `models pull MODEL` | Inspect a cache entry or fetch the primary and auxiliary repositories. Pull accepts `--mirror ENDPOINT`. |
| `models rm MODEL` | Remove primary copies, unused auxiliary repositories and their unreferenced Hugging Face blobs. |
| `route show` | Inspect effective rules, backend and cache status, fallback order and LID clip length. |
| `route set LANG MODEL [--engine NAME]` | Set a language or default route. Local models infer their engine. |
| `route rm LANG`, `route reset` | Clear a language override or reset the routing section. |
| `route fallback ENGINES` | Set a comma-separated fallback order. Repeated names are deduplicated in order. |
| `doctor [--no-network]` | Show versions, paths, hardware, tools, GPU locks, backends, cache totals, routes, issues and release status. |
| `config show`, `config path` | Inspect effective settings or the selected file. |
| `config set KEY VALUE`, `config reset [KEY]` | Write one dotted key, remove an override or reset the whole selected file. |
| `update` | Preview the upgrade and ask for confirmation in an interactive terminal. Redirected input or output and `--json` give a preview only. |
| `update --check [--force]` | Check the latest stable release without prompting or upgrading. `--force` bypasses cached release data. |
| `update --yes` | Apply an available update using the detected installer without prompting. |
| `setup [--yes]` | Configure local backends with `--backends CSV`, `--auto`, `--cpu`, `--cuda`, `--mirror ENDPOINT`, `--zh-model MODEL`, `--default-model MODEL`, `--local-only` and `--pull-models`. |

### Transcription flags

| Group | Flags and behavior |
| --- | --- |
| Selection | `--lang CODE`, `--engine NAME`, `--model NAME` default to `auto`. |
| Hardware | `--device auto/cpu/cuda`, `--device-index N`, `--compute-type TYPE`, `--batch-size auto/N`, `--lock-timeout SECONDS` (default 600). |
| Recognition | `--beam-size N`, `--vad`, `--no-vad`, `--min-silence-duration-ms N`, `--prompt TEXT`, `--hotwords TEXT`. Support varies by engine. |
| Files | `-f/--format CSV` can repeat. Default `json,srt`. Also supports `vtt,txt`. `-o/--out-dir DIR` defaults to the source directory. `--output-stem NAME` replaces the source stem. |
| Progress | `--progress-file PATH` receives atomic JSON with `progress` from 0 to 1 and `segment_count` for local transcription. When duration is known, `current_seconds` and `total_seconds` show the position in the recording. Use a distinct path per job. |
| Models | `--mirror default/huggingface/hf/hf-mirror/modelscope` or a custom Hugging Face HTTP(S) endpoint. |
| Speakers | `--diarize`, `--diarize-backend NAME`, `--num-speakers N`, `--min-speakers N`, `--max-speakers N` and `--cluster-threshold FLOAT` enable speaker labeling (built-in `sherpa-onnx` backend or a custom plugin). `--no-speaker-prefix` hides labels in text and subtitles while preserving JSON. |

Existing output files with the chosen names are replaced atomically, one file at a
time. Use a unique output directory or stem for concurrent jobs on the same media.

## Configuration and storage

`ASR_KIT_HOME` overrides the storage root. Defaults are `%LOCALAPPDATA%\asr-kit`
on Windows or `$XDG_DATA_HOME/asr-kit` on POSIX, falling back to `~/.asr-kit`.
The root contains `envs/`, `models/`, `locks/` and `cache/update.json`.

`asr-kit models path` prints the cache root without creating it. Its JSON result
includes `models_dir`, `huggingface_dir`, `modelscope_dir` and `home_dir`.
`models list` shows the cache directory and separates primary and auxiliary
sizes, for example `848.17 MB (+1.06 GB aux)`. `models info MODEL` shows the
installed path or the download destination. Use `doctor` for the cached aliases
and total across the entire cache, counting shared files once.

`models rm MODEL` checks for other cached models, including custom aliases,
before removing auxiliary repositories. For example, removing Paraformer
keeps the shared VAD when SenseVoice still uses it. If the primary model
is absent, the command leaves auxiliaries alone. The JSON receipt includes
`removed_aux`, `pruned_blobs` and `reclaimed_bytes`. Removing a model leaves
language routes in place. If a route still selects it, asr-kit warns that
the next use will download it again. Use `asr-kit route set LANG MODEL` to
change the selection.

Settings merge in increasing precedence from defaults, the first user file found
(`config.yaml`, `config.yml`, `config.json`), an explicit `--config` file,
`ASR_KIT_*` environment variables and CLI options. Examples include
`ASR_KIT_DEVICE=cpu` and `ASR_KIT_RETRY__MAX_ATTEMPTS=2`. The built-in reader
supports JSON and a YAML subset with nested mappings, scalars and scalar lists.
Without PyYAML, the writer stores JSON. Configuration edits target the explicit
file when given, otherwise the user file. Values accept JSON or plain strings.

`config set` saves unknown keys and warns about possible typos. For example,
`asr-kit config set devcie cpu` suggests `device`. Remove the stray key with
`asr-kit config reset devcie`. JSON callers receive suggestions in `warnings`.
Model aliases, options under known engines and new language routes are extensible.

```sh
asr-kit config set device cpu
asr-kit config set routing.fallback_chain '["faster-whisper","funasr"]'
asr-kit config set update.enabled false
asr-kit config reset device
```

The local model catalog includes `large-v3-turbo-ct2` (also `large-v3-turbo`),
`large-v3`, `medium`, `small`, `base`, `tiny`, `paraformer-zh`,
`sensevoice-small` (also `SenseVoiceSmall`) and `sherpa-pyannote-3dspeaker`
(also `sherpa-diarization`, for `sherpa-onnx`). A custom `org/repo` or a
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
purposes. Use `backend install --mirror` for a custom package index. A custom
URL passed to `setup --mirror` is saved for Hugging Face downloads. The legacy
`setup --mirror tuna` and `setup --mirror aliyun` options affect package
installation only and preserve the configured model mirror.

## Agent contract

Use `--json` on commands. Parse one UTF-8 JSON object from stdout. Progress
streaming is disabled and nonfatal diagnostics appear in `warnings`.
Help and version are human-readable.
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

`setup --json` never prompts. Inspect `data.missing`, `data.accelerator`,
`data.routing` and `data.models_to_pull`. The latter lists uncached candidates.
`data.pull_models` indicates whether downloads are requested. Present the plan
and pass `--yes` after the user approves. `models list --json` keeps one flat
list of records. `route show --json` returns `by_language`, `fallback_chain`,
`lid_clip_sec` and a `routes` list with per-rule availability and cache status.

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

The release check sends one `HEAD` request to the latest release page for
`AloneAtWar/asr-kit` on GitHub. It reads the stable version from the redirect
without downloading the page or using GitHub's REST API quota. If that fails
and more than 0.2 seconds remain, it tries the REST API. Both requests share a
default timeout of 3 seconds. Successful checks are cached for 24 hours by
default. Offline, malformed or unavailable release information leaves the
command usable. `doctor --no-network` can reuse a fresh cache.
Disable passive checks with `ASR_KIT_NO_UPDATE_CHECK=1` or `update.enabled=false`.
Manual checks with `update --check --force`, upgrade previews and `update --yes`
still fetch release information. Pass `--no-update-check` to skip the check for
that invocation, including a forced check or upgrade.

When a transcribe or doctor envelope includes `update_available`, finish the
requested work and tell the user the `current` and `latest` versions. Offer
`release_url` and `upgrade_cmd`. Ask before upgrading.
The human `doctor` report suggests `asr-kit update` only when a newer release
is available.

- `asr-kit update` shows the installer command. When both input and output are
  terminals and an upgrade can run, it asks `Upgrade now? [Y/n]`. Press Enter
  or type `y` to run the displayed command. Type `n` to leave it for later.
- `asr-kit update --json` is a dry run. Redirecting either input or output also
  skips the prompt. A runnable preview includes the next step in `next_action`.
- `asr-kit update --yes` applies an available upgrade without a prompt, including
  with `--json`. If a refresh fails, it can use a cached release within its TTL.
- `asr-kit update --check` reports status only. Add `--force` to refresh it.

The updater recognizes uv tool, pipx, pip and editable installs. For pip installs
from Git over HTTP or HTTPS, the upgrade uses the original repository.
Editable checkouts remain under the developer's control.

## Speaker diarization

Install the lightweight isolated `sherpa-onnx` diarization backend (ONNX Runtime,
no PyTorch required) and optionally pre-download its models (~35 MB total,
selectively fetched without requiring a Hugging Face token):

```sh
asr-kit backend install sherpa-onnx --cpu
asr-kit models pull sherpa-diarization          # optional: auto-downloads on first --diarize use
asr-kit transcribe meeting.mp4 --diarize --num-speakers 2
```

- **Compatibility:** `--diarize` is opt-in and off by default. Transcript JSON
  keeps the same v1.0 schema (`diarization` + per-segment `speaker`), and SRT /
  VTT / TXT render `[SPEAKER_00]` prefixes (ordered by first appearance) unless
  `--no-speaker-prefix` is passed.
- **Model installation:** Both manual (`asr-kit models pull sherpa-diarization`)
  and automatic on-first-use downloads are supported, sharing the same cache and
  `--mirror` failover (`huggingface` → `hf-mirror` or custom URL).
- **Audio handling & tuning:** Standard 16 kHz mono 16-bit PCM WAV files are
  passed directly to the worker; other audio/video formats are converted to a
  temporary 16 kHz mono WAV via FFmpeg. Tune clustering via `--cluster-threshold`
  (default `0.65`) or config keys (`diarization.model`,
  `diarization.cluster_threshold`, `diarization.min_duration_on`,
  `diarization.min_duration_off`, `diarization.num_threads`). Because
  `sherpa-onnx` offline diarization runs unbatched, it executes on multi-threaded
  CPU by default even when ASR uses CUDA.
- **Alignment:** When word or character timestamps are available (`faster-whisper`
  enables `word_timestamps` automatically under `--diarize`, and `funasr`
  `paraformer-zh` uses native or `funasr/fa-zh` forced-alignment timestamps),
  turns are aligned at word/character granularity with short-glitch smoothing,
  punctuation/pause boundary snapping and splitting at speaker transitions. In
  auto-speaker mode, `sherpa-onnx` also runs a lightweight embedding-centroid
  consolidation pass to merge fragmented same-speaker clusters on long
  recordings and enforce `--max-speakers`. Engines without word timings fall
  back to segment-level overlap attribution. Generic `SPEAKER_XX` IDs are
  renumbered contiguously by first appearance in the final transcript.
