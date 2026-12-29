# Changelog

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
