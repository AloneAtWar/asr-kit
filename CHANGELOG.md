# Changelog

## v0.1.5

Windows CUDA DLL discovery fix for `faster-whisper` and built-in `sherpa-onnx` speaker diarization.

- Fixed `register_nvidia_dll_dirs()` on Windows to idempotently prepend discovered NVIDIA wheel library directories (`cublas`, `cudnn`, `cuda_runtime`, `cuda_nvrtc`) to `os.environ["PATH"]` alongside `os.add_dll_directory()`, preventing `faster-whisper` (`ctranslate2.dll`) from failing to load `cublas64_12.dll` and silently falling back to CPU when no system-wide CUDA Toolkit is on `PATH` (#3, #4).
- Added the built-in `sherpa-onnx` offline speaker diarization backend (`--diarize`, `--diarize-backend sherpa-onnx`, `asr-kit backend install sherpa-onnx`) with `sherpa-pyannote-3dspeaker` model catalog support, isolated worker execution, and safe internal Hugging Face blob symlink resolution (#1).

## v0.1.4

Accurate Hugging Face shared-blob sizing, safe cache reclamation, interactive update confirmation, and holistic CLI UX polish.

- Fixed disk size accounting for Hugging Face 1.x shared-blob symlinks (`hub/blobs/<xx>/<sha256>`) with strict root containment and `(st_dev, st_ino)` deduplication, reporting accurate primary sizes, auxiliary sizes (`(+... aux)` in `models list` and `Auxiliary size` in `models info`), and deduplicated cache totals in `doctor`.
- Upgraded `asr-kit models rm` to safely prune unreferenced auxiliary repositories (preserving shared dependencies still used by other cached models or custom aliases) and orphan Hugging Face shared blobs, reporting `removed_aux`, `pruned_blobs`, `reclaimed_bytes`, and warning when a removed model is still referenced by an active route.
- Added `asr-kit models path [--json]` and surfaced the shared model cache path in `models list` and uncached `models info` views.
- Upgraded bare `asr-kit update` in interactive terminals to prompt `Upgrade now? [Y/n]` and run the previewed installer command without re-fetching release metadata (`--json` and non-TTY streams stay non-interactive with clear `next_action`).
- Added live redacted `stderr` progress streaming in interactive terminals for `backend install`/`repair`, `models pull`, `setup`, `update --yes`, and first-time downloads during `transcribe` (quiet in `--json` mode, routing warnings into the JSON envelope).
- Enriched human `transcribe` summaries with actual device, elapsed time, and RTF; listed cached model aliases inline in `doctor` and omitted the `Upgrade` line when already up to date.
- Added typo suggestions on `config set` for unknown keys (while keeping extensible sections allowed), completed `--help` descriptions for all subcommands and options, added human summaries for `backend` / `models rm`, and expanded `setup` Step 2 mirror descriptions.

## v0.1.3

Multi-source automatic model failover and actionable error diagnostics.

- Added automatic multi-source failover for model downloads (`ModelScope → Hugging Face → hf-mirror` for FunASR models including VAD/punctuation aux repos; `Hugging Face ↔ hf-mirror` for faster-whisper; private custom mirror URLs isolated without leaking to public hubs).
- Moved uncached model auto-download in `transcribe` before acquiring the GPU lock, and added offline worker loading (`HF_HUB_OFFLINE=1` / `FUNASR_MODELSCOPE_LOCAL_ONLY=1` with `hub="hf"`/`"ms"`) from whichever cached hub succeeded.
- Updated `models list`, `models info`, `models rm`, and `route show` to recognize cached models across all sources without duplicate unknown entries.
- Added `extract_error_summary()` and upgraded human CLI error reporting to print per-attempt failure reasons, `Cause:`, and `Hint:` cleanly to stderr (with HTML stripping and secret redaction).
- Allowed `asr-kit update --yes` to fall back to a fresh 24h cache if the forced online check fails transiently.

## v0.1.2

Update-check reliability fix for shared/NAT/VPN IPs.

- Switched release update checks to single-hop no-redirect `HEAD https://github.com/<repo>/releases/latest` (reading the `302 Location` tag directly) with GitHub REST API fallback, avoiding unauthenticated `HTTP 403` rate limits.
- Raised default `update.timeout_sec` from `1.5s` to `3.0s` while keeping wall-clock bounds and 24-hour caching.

## v0.1.1

CLI usability, routing policy management, and guided setup improvements.

- Added `asr-kit route` (`show`, `set`, `rm`, `fallback`, `reset`) with language normalization, catalog model-to-engine inference, mismatch validation, and broken-route diagnostics.
- Added CJK-aware human-readable tables and sectioned summaries for `models list`, `models info`, `backend list`, `route show`, `doctor`, `config show`, `setup`, and `update` (keeping `--json` envelopes unchanged).
- Split `asr-kit models list` human view into Installed Models and Available to Download sections with active route badges and `--available` filter.
- Upgraded `asr-kit setup` with a 4-step interactive terminal wizard (backends & accelerator, download mirror, language/model routing policy, and optional model pre-download) plus non-interactive flags (`--zh-model`, `--default-model`, `--local-only`, `--pull-models`).

## v0.1.0

Initial release of asr-kit for Python 3.10 and later.

- Added seven CLI commands, UTF-8 JSON envelopes, structured failures and atomic output files.
- Added faster-whisper, FunASR and cloud transcription with automatic language routing.
- Added isolated backend environments, a shared model catalog, GPU locking and CUDA memory recovery.
- Added JSON schema 1.0, SRT, WebVTT and plain text output, including nullable speaker labels.
- Added local diagnostics and cached stable-release notices with opt-in upgrades.
- Reserved the diarization plugin interface for v0.2. No built-in diarizer ships in this release.
