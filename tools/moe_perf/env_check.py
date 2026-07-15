#!/usr/bin/env python3
"""Collect WSL/C500 environment facts without requiring GPU dependencies."""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


KEY_FILES = [
    "race_tests/moe/custom_fusedmoe.py",
    "race_tests/moe/fusedmoe_benchmark.py",
    "race_tests/moe/ref_fusedmoe.py",
    "race_tests/moe/moe_test_configs.json",
    "race_tests/moe/submission.py",
]

OPTIONAL_IMPORTS = [
    ("torch", "torch"),
    ("tilelang", "tilelang"),
    ("apache-tvm-ffi", "tvm_ffi"),
]

MACA_COMMANDS = ["mx-smi", "mcprofiler", "mxcc"]


def _run(cmd: Sequence[str], cwd: Path | None = None, timeout: float = 5.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def find_git_root(start: Path | None = None) -> Path | None:
    search = (start or Path.cwd()).resolve()
    if search.is_file():
        search = search.parent
    for parent in [search, *search.parents]:
        if (parent / ".git").exists():
            return parent
    code, stdout, _ = _run(["git", "rev-parse", "--show-toplevel"], cwd=search)
    if code == 0 and stdout:
        return Path(stdout)
    return None


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_text(path: Path, limit: int = 4096) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


def _first_cpu_model() -> str | None:
    info = _read_text(Path("/proc/cpuinfo"), limit=65536)
    for line in info.splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[-1].strip()
    return platform.processor() or None


def _memory_info() -> dict:
    meminfo = _read_text(Path("/proc/meminfo"), limit=16384)
    values: dict[str, int] = {}
    for line in meminfo.splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        parts = raw_value.strip().split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) * 1024
    return {
        "mem_total_bytes": values.get("MemTotal"),
        "mem_available_bytes": values.get("MemAvailable"),
    }


def _wsl_info() -> dict:
    osrelease = _read_text(Path("/proc/sys/kernel/osrelease")).strip()
    proc_version = _read_text(Path("/proc/version")).strip()
    marker = f"{osrelease}\n{proc_version}".lower()
    return {
        "is_wsl": "microsoft" in marker or "wsl" in marker,
        "osrelease": osrelease,
        "proc_version": proc_version,
    }


def _git_info(root: Path | None) -> dict:
    if root is None:
        return {
            "is_git_repo": False,
            "root": None,
            "branch": None,
            "head": None,
            "dirty": None,
            "status_short": None,
        }
    _, branch, _ = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    _, head, _ = _run(["git", "rev-parse", "HEAD"], cwd=root)
    code, status, _ = _run(["git", "status", "--short"], cwd=root)
    return {
        "is_git_repo": True,
        "root": str(root),
        "branch": branch or None,
        "head": head or None,
        "dirty": bool(status) if code == 0 else None,
        "status_short": status,
    }


def _metadata_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _import_probe(display_name: str, module_name: str, timeout: float = 12.0) -> dict:
    script = (
        "import importlib, json, importlib.metadata as md\n"
        f"name={module_name!r}\n"
        f"dist={display_name!r}\n"
        "try:\n"
        "    m=importlib.import_module(name)\n"
        "    version=getattr(m, '__version__', None)\n"
        "    if version is None:\n"
        "        try: version=md.version(dist)\n"
        "        except Exception: version=None\n"
        "    print(json.dumps({'ok': True, 'version': version}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'ok': False, 'version': None, 'error': type(exc).__name__ + ': ' + str(exc)}))\n"
    )
    code, stdout, stderr = _run([sys.executable, "-c", script], timeout=timeout)
    try:
        payload = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except json.JSONDecodeError:
        payload = {}
    return {
        "module": module_name,
        "importable": bool(payload.get("ok")) and code == 0,
        "version": payload.get("version"),
        "metadata_version": _metadata_version(display_name),
        "error": payload.get("error") or (stderr if code != 0 else None),
    }


def _tvm_after_tilelang_probe(timeout: float = 12.0) -> dict:
    script = (
        "import importlib, json, importlib.metadata as md\n"
        "payload={'module':'tvm','importable':False,'version':None,'target_maca_ok':False,'target_maca':None,'error':None}\n"
        "try:\n"
        "    tilelang=importlib.import_module('tilelang')\n"
        "    payload['tilelang_imported_first']=True\n"
        "    tvm=importlib.import_module('tvm')\n"
        "    payload['importable']=True\n"
        "    payload['version']=getattr(tvm, '__version__', None)\n"
        "    try:\n"
        "        target=tvm.target.Target('maca')\n"
        "        payload['target_maca_ok']=True\n"
        "        payload['target_maca']=str(target)\n"
        "    except Exception as exc:\n"
        "        payload['target_maca_error']=type(exc).__name__ + ': ' + str(exc)\n"
        "except Exception as exc:\n"
        "    payload['error']=type(exc).__name__ + ': ' + str(exc)\n"
        "print(json.dumps(payload))\n"
    )
    code, stdout, stderr = _run([sys.executable, "-c", script], timeout=timeout)
    try:
        payload = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except json.JSONDecodeError:
        payload = {}
    return {
        "module": "tvm",
        "importable": bool(payload.get("importable")) and code == 0,
        "version": payload.get("version"),
        "metadata_version": _metadata_version("apache-tvm") or _metadata_version("tvm"),
        "tilelang_imported_first": bool(payload.get("tilelang_imported_first")),
        "target_maca_ok": bool(payload.get("target_maca_ok")) and code == 0,
        "target_maca": payload.get("target_maca"),
        "target_maca_error": payload.get("target_maca_error"),
        "error": payload.get("error") or (stderr if code != 0 else None),
    }


def _torch_cuda_available(timeout: float = 12.0) -> dict:
    script = (
        "import json\n"
        "try:\n"
        "    import torch\n"
        "    print(json.dumps({'torch_importable': True, 'cuda_available': bool(torch.cuda.is_available())}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'torch_importable': False, 'cuda_available': False, 'error': type(exc).__name__ + ': ' + str(exc)}))\n"
    )
    code, stdout, stderr = _run([sys.executable, "-c", script], timeout=timeout)
    try:
        payload = json.loads(stdout.splitlines()[-1]) if stdout else {}
    except json.JSONDecodeError:
        payload = {}
    return {
        "torch_importable": bool(payload.get("torch_importable")) and code == 0,
        "cuda_available": bool(payload.get("cuda_available")) and code == 0,
        "error": payload.get("error") or (stderr if code != 0 else None),
    }


def _parse_first(patterns: Sequence[str], text: str) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return " ".join(group for group in match.groups() if group)
    return None


def _mx_smi_info(path: str | None) -> dict:
    if not path:
        return {
            "available": False,
            "physical_memory": None,
            "slice_ratio": None,
            "memory_quota": None,
            "maca_version": None,
            "error": "mx-smi not found",
        }
    code, stdout, stderr = _run([path], timeout=8.0)
    combined = f"{stdout}\n{stderr}"
    return {
        "available": code == 0,
        "exit_code": code,
        "physical_memory": _parse_first(
            [
                r"(?:physical\s+)?(?:memory|vram|hbm)[^\n:|]*[:|]?\s*([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)",
                r"(?:total)[^\n:|]*(?:memory|vram|hbm)[^\n:|]*[:|]?\s*([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB)",
            ],
            combined,
        ),
        "slice_ratio": _parse_first([r"slice\s*(?:ratio)?[^\n:|]*[:|]\s*([0-9./%]+)"], combined),
        "memory_quota": _parse_first(
            [r"(?:memory|vram|hbm)\s*quota[^\n:|]*[:|]\s*([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB|GB|MB|%)"],
            combined,
        ),
        "maca_version": _parse_first([r"MACA\s*(?:Version|version)?[^\n:|]*[:|]\s*([A-Za-z0-9._+-]+)"], combined),
        "raw_excerpt": combined[:2000],
        "error": stderr if code != 0 else None,
    }


def _key_files(root: Path | None) -> list[dict]:
    base = root or Path.cwd()
    files = []
    for rel in KEY_FILES:
        path = base / rel
        files.append(
            {
                "path": rel,
                "exists": path.exists(),
                "sha256": sha256_file(path),
            }
        )
    return files


def collect_environment() -> dict:
    root = find_git_root() or find_git_root(Path(__file__).resolve())
    imports = {name: _import_probe(name, module) for name, module in OPTIONAL_IMPORTS}
    imports["tvm"] = _tvm_after_tilelang_probe()
    cuda = _torch_cuda_available()
    commands = {name: shutil.which(name) for name in MACA_COMMANDS}
    mx_smi = _mx_smi_info(commands.get("mx-smi"))
    wsl = _wsl_info()

    wsl_static_ok = bool(root) and all(
        item["exists"] for item in _key_files(root) if item["path"] != "race_tests/moe/submission.py"
    )
    c500_ok = (
        not wsl["is_wsl"]
        and Path("/opt/maca").exists()
        and bool(commands.get("mx-smi"))
        and bool(commands.get("mxcc"))
        and imports["torch"]["importable"]
        and imports["tilelang"]["importable"]
        and imports["tvm"]["target_maca_ok"]
        and cuda["cuda_available"]
    )

    return {
        "status": {
            "wsl_static_environment": "PASS" if wsl_static_ok else "WARN",
            "c500_measurement_environment": "PASS" if c500_ok else "SKIP",
            "comparable_to_official_full_card": False,
        },
        "time": {
            "current_time": _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(),
            "timezone": _dt.datetime.now().astimezone().tzname(),
        },
        "system": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "cpu_model": _first_cpu_model(),
            **_memory_info(),
            "wsl": wsl,
        },
        "python": {
            "version": sys.version.replace("\n", " "),
            "executable": sys.executable,
        },
        "git": _git_info(root),
        "key_files": _key_files(root),
        "imports": imports,
        "maca": {
            "opt_maca_exists": Path("/opt/maca").exists(),
            "commands": commands,
            "mx_smi": mx_smi,
        },
        "torch_cuda": cuda,
    }


def _format_bool(value: object) -> str:
    return "yes" if value else "no"


def format_text(env: dict) -> str:
    lines = [
        "MoE Perf Environment Check",
        f"Time: {env['time']['current_time']} ({env['time']['timezone']})",
        f"WSL static environment: {env['status']['wsl_static_environment']}",
        f"C500 measurement environment: {env['status']['c500_measurement_environment']}",
        f"Comparable to official full card: {env['status']['comparable_to_official_full_card']}",
        "",
        f"OS: {env['system']['platform']}",
        f"WSL: {_format_bool(env['system']['wsl']['is_wsl'])}",
        f"CPU: {env['system']['cpu_model']} ({env['system']['cpu_count']} logical)",
        f"MemTotal: {env['system'].get('mem_total_bytes')}",
        f"Python: {env['python']['version']}",
        f"Python executable: {env['python']['executable']}",
        "",
        f"Git root: {env['git']['root']}",
        f"Git branch: {env['git']['branch']}",
        f"Git HEAD: {env['git']['head']}",
        f"Git dirty: {env['git']['dirty']}",
        "",
        "Key files:",
    ]
    for item in env["key_files"]:
        if item["exists"]:
            status = "PASS"
        elif item["path"] == "race_tests/moe/submission.py":
            status = "SKIP"
        else:
            status = "WARN"
        lines.append(f"  {status} {item['path']} sha256={item['sha256']}")
    lines.append("")
    lines.append("Optional imports:")
    for name, item in env["imports"].items():
        status = "PASS" if item["importable"] else "WARN"
        suffix = f" version={item['version']}" if item["version"] else ""
        metadata = f" metadata_version={item['metadata_version']}" if item.get("metadata_version") else ""
        target = ""
        if name == "tvm":
            target = f" target_maca_ok={item.get('target_maca_ok')}"
        error = f" error={item['error']}" if item.get("error") else ""
        lines.append(f"  {status} {name} importable={item['importable']}{suffix}{metadata}{target}{error}")
    lines.extend(
        [
            "",
            f"/opt/maca exists: {env['maca']['opt_maca_exists']}",
            "MACA commands:",
        ]
    )
    for name, path in env["maca"]["commands"].items():
        status = "PASS" if path else "WARN"
        lines.append(f"  {status} {name}: {path}")
    mx_smi = env["maca"]["mx_smi"]
    lines.append(
        "mx-smi parsed: "
        f"physical_memory={mx_smi.get('physical_memory')} "
        f"slice_ratio={mx_smi.get('slice_ratio')} "
        f"memory_quota={mx_smi.get('memory_quota')} "
        f"maca_version={mx_smi.get('maca_version')}"
    )
    lines.append("")
    lines.append(f"torch.cuda.is_available(): {env['torch_cuda']['cuda_available']}")
    if env["torch_cuda"].get("error"):
        lines.append(f"torch cuda probe error: {env['torch_cuda']['error']}")
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect MoE profiling environment facts.")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    parser.add_argument("--output", help="Optional output file. Defaults to stdout.")
    parser.add_argument(
        "--require",
        choices=["none", "wsl-static", "c500"],
        default="none",
        help="Return non-zero if the requested environment is not satisfied.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    env = collect_environment()
    payload = json.dumps(env, indent=2, sort_keys=True) + "\n" if args.format == "json" else format_text(env)

    try:
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding="utf-8")
        else:
            print(payload, end="")
    except OSError as exc:
        print(f"ERROR: unable to write output: {exc}", file=sys.stderr)
        return 1

    if args.require == "wsl-static" and env["status"]["wsl_static_environment"] != "PASS":
        print("ERROR: WSL static check environment is not satisfied", file=sys.stderr)
        return 3
    if args.require == "c500" and env["status"]["c500_measurement_environment"] != "PASS":
        print("ERROR: C500 measurement environment is not satisfied", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
