# asr-kit

asr-kit is a local-first Python toolkit for automatic speech recognition (ASR).
The v0.1.0 foundation includes a versioned transcript schema, subtitle parsers,
formatters, configuration and plugin interfaces. The CLI currently supports
`--help` and `--version`. Transcription backends and diarization plugins are
planned for later milestones.

## Getting started

The core package requires Python 3.10 or newer and has no third-party runtime
dependencies. From a checkout, run the following commands.

```sh
uv sync
uv run asr-kit --version
uv run python -m asr_kit --help
```

For a pip-based development environment, use `python -m pip install -e ".[dev]"`.

## Working with subtitles

```python
from pathlib import Path

from asr_kit.formatters import write_outputs
from asr_kit.parsers import parse_srt_or_vtt

source = Path("talk.srt")
doc = parse_srt_or_vtt(source.read_text(encoding="utf-8"), language="en")
write_outputs(doc, Path("out"), source.stem, "json,vtt,txt")
```

Schema 1.0 includes a nullable `speaker` on every segment. Passing
`include_speaker=False` hides labels in SRT, VTT and TXT while preserving the
full JSON document. Transcript duration is the latest segment end time.
Coverage can exceed 1 when a segment extends past the reported audio duration.

## Configuration

Set `ASR_KIT_HOME` to choose the data directory. The platform defaults are
`%LOCALAPPDATA%\asr-kit` on Windows and `$XDG_DATA_HOME/asr-kit` on POSIX.
Both fall back to `~/.asr-kit` when the relevant variable is unset.

`asr_kit.config.load_config()` layers defaults, the first available user file
(`config.yaml`, `config.yml`, `config.json`), an explicit file, environment
variables and CLI overrides in increasing precedence. Use `ASR_KIT_DEVICE=cpu`
for a top-level key or `ASR_KIT_RETRY__MAX_ATTEMPTS=2` for a nested one.

The built-in loader accepts JSON and a YAML subset with nested mappings,
scalars and scalar lists. Install `.[yaml]` for full YAML parsing. Without
PyYAML, the writer saves JSON, which both loaders can read.
