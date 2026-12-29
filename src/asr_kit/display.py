"""Plain-text views for humans. Machine output goes through the JSON envelope."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .errors import ASRKitError
from .logging_utils import extract_error_summary
from .routing_config import model_routes

Row = Mapping[str, Any]


def error_details(error: ASRKitError) -> str:
    """The stderr logger prefixes the first line and scrubs the complete message."""
    lines = [f"{error} ({error.code})"]
    attempts = error.details.get("attempts")
    if isinstance(attempts, list) and attempts:
        for attempt in attempts:
            if not isinstance(attempt, Mapping) or attempt.get("status") in ("ok", "success"):
                continue
            label = attempt.get("source") or attempt.get("engine") or "attempt"
            if repo := attempt.get("repo_id"):
                label = f"{label} ({repo})"
            reason = (
                attempt.get("reason")
                or attempt.get("message")
                or attempt.get("code")
                or attempt.get("status")
                or "failed"
            )
            lines.append(f"  - {label}: {reason}")
    elif cause := extract_error_summary(str(error.details.get("stderr") or "")):
        lines.append(f"  Cause: {cause}")
    if error.suggested_action:
        lines.append(f"  Hint: {error.suggested_action}")
    return "\n".join(lines)


def download(data: Row) -> str:
    return f"Downloaded {data['alias']} via {data['source_label']} ({data['repo_id']})"


def display_width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        for char in text
        if not unicodedata.combining(char) and unicodedata.category(char) not in ("Mn", "Cf")
    )


def format_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Pad by terminal columns and omit trailing whitespace."""
    lines = [headers, *rows]
    widths = [max(map(display_width, column)) for column in zip(*lines, strict=True)]
    return "\n".join(
        "  ".join(
            cell + " " * (width - display_width(cell))
            for cell, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in lines
    )


def _size(value: float, units: Sequence[str], scale: int) -> str:
    unit = units[0]
    for larger in units[1:]:
        if value < scale:
            break
        value /= scale
        unit = larger
    return f"{round(value, 2):g} {unit}"


def format_bytes(count: int) -> str:
    return _size(count, ("B", "KB", "MB", "GB", "TB"), 1024)


def format_mb(count: int) -> str:
    return _size(count, ("MB", "GB", "TB"), 1000) if count else "-"


def _joined(values: Iterable[str]) -> str:
    return ", ".join(values) or "-"


def _aux(row: Row) -> str:
    if not row["aux_repos"]:
        return "-"
    return "ready" if row["aux_installed"] else "missing"


def model_removed(data: Row) -> str:
    if not data["removed"]:
        return f"Model {data['alias']} is not installed."
    details = [f"reclaimed {format_bytes(data['reclaimed_bytes'])}"]
    if count := data.get("pruned_blobs"):
        details.append(f"pruned {count} shared blob{'s' if count != 1 else ''}")
    if auxiliary := data.get("removed_aux"):
        details.append(f"removed unused aux {_joined(auxiliary)}")
    return f"Removed {data['alias']} ({' · '.join(details)})"


def _installed_size(row: Row) -> str:
    size = format_bytes(row["size_bytes"])
    if row.get("aux_size_bytes", 0) > 0:
        size += f" (+{format_bytes(row['aux_size_bytes'])} aux)"
    return size


def models(
    rows: list[dict[str, Any]],
    config: Row,
    *,
    installed: bool,
    available: bool,
    models_dir: Path | None = None,
) -> str:
    tags = model_routes(config)

    def routes(row: Row) -> str:
        return _joined(tags.get((row["source"], row["repo_id"]), ()))

    sections = []
    if not available:
        cached = [
            (r["alias"], r["engine"], _installed_size(r), routes(r), _aux(r))
            for r in rows
            if r["installed"]
        ]
        body = (
            format_table(("NAME", "ENGINE", "SIZE", "ROUTE", "AUX"), cached)
            if cached
            else "(none installed yet)"
        )
        sections.append(f"Installed Models ({len(cached)})\n{body}")
    if not installed:
        pending = [
            (
                r["alias"],
                _joined(r["aliases"]),
                r["engine"],
                _joined(r["languages"]),
                format_mb(r["approx_size_mb"]),
                format_mb(r["min_vram_mb"]),
                r["source"],
                routes(r),
            )
            for r in rows
            if not r["installed"]
        ]
        body = (
            format_table(
                ("NAME", "ALIASES", "ENGINE", "LANGS", "SIZE", "VRAM", "SOURCE", "ROUTE"),
                pending,
            )
            if pending
            else "(all models cached)"
        )
        sections.append(f"Available to Download ({len(pending)})\n{body}")
    footer = (
        "Tip: run 'asr-kit models pull <model>' to download, "
        "or 'asr-kit route show' to view/edit routing."
    )
    if models_dir is not None:
        footer = f"Model cache  {models_dir}  (set ASR_KIT_HOME to change root)\n{footer}"
    sections.append(footer)
    return "\n\n".join(sections)


def model_info(row: Row, config: Row, *, models_dir: Path | None = None) -> str:
    tags = model_routes(config).get((row["source"], row["repo_id"]), ())
    source = next(
        (alt for alt in row.get("alt_sources", ()) if alt["source"] == row.get("cached_source")),
        row,
    )
    auxiliary = "\n".join(f"                 {repo}" for repo in source["aux_repos"])
    if row.get("aux_size_bytes", 0) > 0:
        auxiliary += f"\nAuxiliary size   {format_bytes(row['aux_size_bytes'])}"
    cache = row["cache_path"] or "-"
    if not row["installed"] and models_dir is not None:
        cache = f"- (downloads to {models_dir})"
    return "\n".join(
        [
            f"{row['alias']}  ·  {row['description']}",
            f"Repository ID    {source['repo_id']}",
            f"Engine           {row['engine']}",
            f"Source           {source['source']}",
            f"Aliases          {_joined(row['aliases'])}",
            f"Languages        {_joined(row['languages'])}",
            f"Approx. size     {format_mb(row['approx_size_mb'])}",
            f"Min VRAM         {format_mb(row['min_vram_mb'])}",
            f"Installed        {'yes' if row['installed'] else 'no'}",
            f"Cache path       {cache}",
            f"Disk size        {format_bytes(row['size_bytes'])}",
            f"Auxiliary repos  {_aux(row)}\n{auxiliary}" if auxiliary else "Auxiliary repos  -",
            f"Routes           {_joined(tags)}",
        ]
    )


def backend_installed(data: Row, *, repaired: bool = False) -> str:
    verb = "Rebuilt" if repaired else "Installed"
    return (
        f"{verb} {data['backend']} ({data['accelerator']}, Python {data['python_version']}) "
        f"at {data['env_dir']}"
    )


def backend_uninstalled(data: Row) -> str:
    if data["removed"]:
        return f"Removed {data['backend']} environment ({data['env_dir']})"
    return f"Backend {data['backend']} is not installed."


def backends(rows: Iterable[Row]) -> str:
    def status(row: Row) -> str:
        if row["mode"] == "api":
            return "configured" if row["installed"] else "no key"
        return "installed" if row["installed"] else "missing"

    return format_table(
        ("BACKEND", "STATUS", "MODE", "ACCELERATOR", "SIZE", "DETAIL"),
        (
            (
                row["backend"],
                status(row),
                row["mode"],
                "-" if row["accelerator"] == "unknown" else row["accelerator"],
                format_bytes(row["env_size_bytes"]) if row["env_dir"] else "-",
                row["python_path"] or row.get("api_key_env") or "-",
            )
            for row in rows
        ),
    )


def routing_summary(routing: Row) -> str:
    rules = "  ·  ".join(
        f"{lang} → {rule['engine']} / {rule.get('model', 'auto')}"
        for lang, rule in routing["by_language"].items()
    )
    return f"{rules}\nFallback chain  {' → '.join(routing['fallback_chain'])}"


def routes(report: Row) -> str:
    rows = []
    for rule in report["routes"]:
        if rule.get("invalid_field") == "engine":
            backend, cache = "invalid", "-"
        elif rule["engine"] == "cloud-asr":
            backend = "configured" if rule["backend_installed"] else "no key"
            cache = "remote"
        else:
            backend = "installed" if rule["backend_installed"] else "missing"
            cache = "cached" if rule["model_cached"] else "missing"
            if rule.get("invalid_field") == "model":
                cache = "invalid"
        rows.append((rule["language"], rule["engine"], rule["model"], backend, cache))
    return "\n".join(
        [
            format_table(("LANGUAGE", "ENGINE", "MODEL", "BACKEND", "MODEL CACHE"), rows),
            "",
            f"Fallback chain  {' → '.join(report['fallback_chain'])}",
            f"LID clip        {report['lid_clip_sec']} s",
        ]
    )


def hardware(info: Row) -> str:
    gpu = info["nvidia"]
    cards = [
        f"{card['name']} ({card['memory_free_mb']:,} / {card['memory_total_mb']:,} MB free)"
        for card in gpu.get("devices", [])
    ]
    if cards:
        return _joined(cards)
    return "NVIDIA CUDA" if gpu["available"] else "CPU only"


def update(data: Row, *, upgrade_hint: str | None = None) -> str:
    if data.get("executed"):
        state = "Upgrade completed"
    elif data.get("update_available"):
        state = "Update available"
    elif data.get("latest"):
        state = "Up to date"
    elif not data.get("enabled", True):
        state = "Update checks disabled"
    else:
        state = "Release information unavailable"
    if data.get("from_cache"):
        state += " (cached)"
    lines = [
        f"{state}  ·  Current {data.get('current', '-')}  ·  Latest {data.get('latest') or '-'}"
    ]
    if data.get("method"):
        lines.append(f"Install method   {data['method']}")
    command = upgrade_hint or data.get("command") or data.get("upgrade_cmd")
    if command and (data.get("update_available") or data.get("executed")):
        lines.append(f"Upgrade          {command}")
    return "\n".join(lines)


def doctor(data: Row) -> str:
    hw, locks, cache = data["hardware"], data["gpu_locks"], data["models"]
    models = f"Models  {cache['installed_count']} cached"
    if aliases := cache.get("installed_aliases"):
        models += f" ({_joined(aliases)})"
    tools = "\n".join(f"  {name:<8} {path or 'missing'}" for name, path in data["tools"].items())
    active = locks["active_locks"]
    owners = "".join(
        f"\n  GPU {lock['device_index']}  PID {lock.get('pid', '-')}" for lock in active
    )
    issues = "\n".join(f"  - {issue}" for issue in data["issues"]) or "  None"
    return "\n\n".join(
        [
            f"asr-kit {data['version']}\nHome  {data['home']['root']}",
            f"Hardware  {hw['os']} {hw['arch']}  ·  {hw['cpu_count']} CPUs\n"
            f"GPU       {hardware(hw)}",
            f"Tools\n{tools}",
            f"GPU Locks  {len(active)} active, {len(locks['stale_locks'])} stale{owners}",
            "Backends\n" + backends(data["backends"]),
            f"{models}  ·  {format_bytes(cache['total_size_bytes'])}",
            "Routing\n" + routing_summary(data["routing"]),
            "Update status\n" + update(data["update_status"], upgrade_hint="asr-kit update"),
            "Issues\n" + issues,
        ]
    )


def setup(data: Row) -> str:
    complete = data["executed"]
    state = "Setup complete" if complete else "Setup plan"
    progress = "Installed" if complete else "To install"
    lines = [
        f"{state}  ·  {data['accelerator']}  ·  Mirror {data['mirror']}",
        f"Backends  {_joined(data['backends'])}",
        f"{progress}  {_joined(data['missing'])}",
        routing_summary(data["routing"]),
    ]
    if data["models_to_pull"]:
        label = "Uncached"
        if data["pull_models"]:
            label = "Downloaded" if complete else "To download"
        lines.append(f"{label}  {_joined(data['models_to_pull'])}")
    elif data["backends"]:
        lines.append("No pending model downloads for the selected backends.")
    if not data["missing"] and data["backends"]:
        lines.append("All selected backends are available.")
    return "\n".join(lines)


def settings(data: Row, indent: str = "") -> str:
    """Render nested settings or a command receipt with simple indented keys."""
    lines = []
    for key, value in data.items():
        label = f"{indent}{key}:"
        if isinstance(value, Mapping):
            lines.append(label + ("\n" + settings(value, indent + "  ") if value else " -"))
        elif isinstance(value, (list, tuple)):
            lines.append(label + " " + _joined(str(item) for item in value))
        elif isinstance(value, bool):
            lines.append(f"{label} {str(value).lower()}")
        else:
            lines.append(f"{label} {value if value is not None else '-'}")
    return "\n".join(lines)
