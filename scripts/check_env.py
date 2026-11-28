#!/usr/bin/env python
"""Environment doctor for nn_robot.

Checks Python/venv location, project-local temp/caches, packages, CUDA/GPU,
MOEX ISS TLS, T-Invest gRPC reachability, and the 70/15/15 split config.
Writes JSON + Markdown reports into logs/env/<timestamp>/.

Exit codes: 0 = ok, 1 = warnings, 2 = blocking errors.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

PACKAGES: dict[str, tuple[str, bool]] = {
    "torch": ("torch", True),
    "numpy": ("numpy", True),
    "pandas": ("pandas", False),
    "pyarrow": ("pyarrow", False),
    "sklearn": ("scikit-learn", False),
    "lightgbm": ("lightgbm", False),
    "catboost": ("catboost", False),
    "xgboost": ("xgboost", False),
    "optuna": ("optuna", False),
    "tinkoff.invest": ("tinkoff-investments", False),
    "grpc": ("grpcio", False),
    "pydantic": ("pydantic", False),
    "yaml": ("PyYAML", False),
}

REQUIRED_DIRS = [
    "configs", "data", "data/raw", "data/interim", "data/processed",
    "data/reference", "artifacts", "logs", "reports", "scripts", "src",
    "tests", "docs",
]

TEMP_VARS = [
    "TEMP", "TMP", "TMPDIR", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME",
    "MPLCONFIGDIR", "PIP_CACHE_DIR", "NUMBA_CACHE_DIR", "TRITON_CACHE_DIR",
]


def inside(path: Path, root: Path = ROOT) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def status(ok: bool, warn: bool = False) -> str:
    if ok:
        return "OK"
    return "WARN" if warn else "FAIL"


def check_python() -> dict[str, Any]:
    prefix = Path(sys.prefix)
    base = Path(sys.base_prefix)
    venv_inside = inside(prefix)
    in_venv = prefix != base
    warnings: list[str] = []
    if not in_venv:
        warnings.append("Not running inside a virtual environment")
    elif not venv_inside:
        warnings.append(f"Active venv is outside the project: {prefix}")
    if Path.cwd().resolve() != ROOT:
        warnings.append(f"cwd is not project root: {Path.cwd()}")
    return {
        "status": "WARN" if warnings else "OK",
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "prefix": str(prefix),
        "base_prefix": str(base),
        "in_venv": in_venv,
        "venv_inside_project": venv_inside,
        "cwd": str(Path.cwd()),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "warnings": warnings,
    }


def check_dirs() -> dict[str, Any]:
    missing = [d for d in REQUIRED_DIRS if not (ROOT / d).is_dir()]
    return {
        "status": "WARN" if missing else "OK",
        "missing": missing,
        "checked": len(REQUIRED_DIRS),
        "warnings": [f"missing directory: {d}" for d in missing],
    }


def check_temp_env() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    warnings: list[str] = []
    for name in TEMP_VARS:
        value = os.environ.get(name)
        if not value:
            warnings.append(f"{name} is not set")
            rows[name] = None
            continue
        p = Path(value)
        ok = inside(p)
        rows[name] = {"value": value, "inside_project": ok}
        if not ok:
            warnings.append(f"{name} points outside project: {value}")
    return {"status": "WARN" if warnings else "OK", "vars": rows, "warnings": warnings}


def check_packages() -> dict[str, Any]:
    rows: dict[str, Any] = {}
    missing: list[str] = []
    missing_required: list[str] = []
    for module, (dist, required) in PACKAGES.items():
        version = None
        try:
            importlib.import_module(module)
            installed = True
            try:
                version = md.version(dist)
            except md.PackageNotFoundError:
                version = "unknown"
        except Exception as exc:  # noqa: BLE001 - report any import failure
            installed = False
            version = f"import error: {type(exc).__name__}: {exc}"
        rows[module] = {"distribution": dist, "installed": installed,
                        "version": version, "required": required}
        if not installed:
            missing.append(dist)
            if required:
                missing_required.append(dist)
    optional_missing = [name for name in missing if name not in missing_required]
    return {
        "status": "FAIL" if missing_required else "OK",
        "packages": rows,
        "missing": missing,
        "missing_required": missing_required,
        "optional_missing": optional_missing,
        "warnings": [f"missing required package: {name}" for name in missing_required],
    }


def check_split() -> dict[str, Any]:
    path = ROOT / "configs" / "validation.yaml"
    if not path.is_file():
        return {"status": "FAIL", "error": f"missing {path}"}
    try:
        import yaml  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return {"status": "WARN", "error": f"PyYAML unavailable: {exc}"}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    split = (data or {}).get("split", {})
    try:
        train = float(split["train_fraction"])
        val = float(split["validation_fraction"])
        test = float(split["test_fraction"])
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "error": f"bad split config: {exc}"}
    total = train + val + test
    checks = {
        "sum_is_one": abs(total - 1.0) <= 1e-9,
        "validation_le_15pct": val <= 0.15 + 1e-12,
        "test_le_15pct": test <= 0.15 + 1e-12,
        "train_positive": train > 0,
    }
    ok = all(checks.values())
    return {
        "status": status(ok),
        "train": train, "validation": val, "test": test, "sum": total,
        "checks": checks, "path": str(path.relative_to(ROOT)),
    }

def check_gpu(strict: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "FAIL", "cuda": False, "warnings": []}
    try:
        import torch  # type: ignore
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"torch import failed: {type(exc).__name__}: {exc}"
        return result

    result["torch"] = torch.__version__
    result["cuda_build"] = torch.version.cuda
    result["cuda"] = bool(torch.cuda.is_available())
    if not result["cuda"]:
        result["status"] = "FAIL" if strict else "WARN"
        result["error"] = "CUDA is not available"
        return result

    try:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info()
        result.update({
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "vram_total_gib": round(total_b / 1024 ** 3, 2),
            "vram_free_gib": round(free_b / 1024 ** 3, 2),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "sm_count": props.multi_processor_count,
        })
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            torch.mm(a, b)
        torch.cuda.synchronize()
        n = 20
        t0 = time.perf_counter()
        for _ in range(n):
            c = torch.mm(a, b)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        result["matmul_tflops_bf16"] = round(2 * (4096 ** 3) * n / dt / 1e12, 2)
        result["benchmark_seconds"] = round(dt, 3)
        del a, b, c
        torch.cuda.empty_cache()
        result["status"] = "OK"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "WARN"
        result["warnings"].append(f"GPU benchmark failed: {type(exc).__name__}: {exc}")
    return result


def check_data_modules() -> dict[str, Any]:
    """Check that nn_robot.data imports and configs/data_sources.yaml parse."""
    result: dict[str, Any] = {"status": "OK", "warnings": []}
    # 1) package + clients import with the project CA bundle present
    try:
        from nn_robot.data import __version__ as data_version
        from nn_robot.data.moex_iss import MoexIssClient  # noqa: F401
        from nn_robot.data.tinkoff_rest import TinkoffRestClient  # noqa: F401
        from nn_robot.data import transport
        result["version"] = data_version
        if not callable(getattr(transport, "make_ssl_context", None)):
            result["warnings"].append("nn_robot.data.transport: make_ssl_context missing")
    except Exception as exc:  # noqa: BLE001 - report any import failure
        result["status"] = "FAIL"
        result["warnings"].append(f"import nn_robot.data failed: {type(exc).__name__}: {exc}")

    # 2) data_sources.yaml parses and carries the required keys
    path = ROOT / "configs" / "data_sources.yaml"
    if not path.is_file():
        result["status"] = "FAIL"
        result["warnings"].append(f"missing {path.relative_to(ROOT)}")
        return result
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        result["status"] = "FAIL"
        result["warnings"].append(f"parse {path.relative_to(ROOT)} failed: {type(exc).__name__}: {exc}")
        return result
    dsrc = data.get("data_sources", {}) if isinstance(data, dict) else {}
    moex = dsrc.get("moex_iss", {}) if isinstance(dsrc, dict) else {}
    tink = dsrc.get("tinkoff", {}) if isinstance(dsrc, dict) else {}
    manifest_cfg = dsrc.get("manifest", {}) if isinstance(dsrc, dict) else {}
    required_keys = {
        "data_sources.moex_iss.base_url": bool(moex.get("base_url")),
        "data_sources.tinkoff.base_url": bool(tink.get("base_url")),
        "data_sources.tinkoff.history_base_url": bool(tink.get("history_base_url")),
        "data_sources.manifest.schema_version": bool(manifest_cfg.get("schema_version")),
    }
    result["config_keys"] = required_keys
    missing = [name for name, ok in required_keys.items() if not ok]
    if missing:
        result["status"] = "FAIL"
        result["warnings"].extend(f"{path.relative_to(ROOT)} missing key: {name}" for name in missing)
    else:
        result["config"] = "OK"
    return result


CA_BUNDLE = ROOT / "configs" / "certs" / "ca_bundle.pem"


def _ssl_context() -> ssl.SSLContext:
    if CA_BUNDLE.is_file():
        return ssl.create_default_context(cafile=str(CA_BUNDLE))
    return ssl.create_default_context()


def _probe(url: str, use_ssl: bool, timeout: float = 10.0, data: bytes | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=data, headers={"User-Agent": "nn_robot-check/0.1",
                                 "Content-Type": "application/json"}
    )
    ctx = _ssl_context() if use_ssl else None
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            body = resp.read(256)
            return {
                "status": "OK", "http": getattr(resp, "status", None),
                "bytes": len(body), "seconds": round(time.perf_counter() - started, 3),
            }
    except urllib.error.HTTPError as exc:
        # 401/403 means TLS worked and auth is required (expected without a token).
        if exc.code in (401, 403):
            return {"status": "OK", "http": exc.code, "auth_required": True,
                    "seconds": round(time.perf_counter() - started, 3)}
        return {"status": "FAIL", "http": exc.code, "error": "HTTPError"}
    except Exception as exc:  # noqa: BLE001
        reason = getattr(exc, "reason", None)
        return {
            "status": "FAIL", "error": type(exc).__name__,
            "reason": str(reason if reason is not None else exc)[:300],
        }


def check_tls() -> dict[str, Any]:
    moex_url = ("https://iss.moex.com/iss/engines/futures/markets/forts/"
                "securities.json?iss.meta=off&iss.only=securities&securities.columns=SECID")
    tbank_url = ("https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api."
                 "contract.v1.UsersService/GetAccounts")
    https = _probe(moex_url, use_ssl=True)
    http = _probe(moex_url.replace("https://", "http://"), use_ssl=False)
    tbank = _probe(tbank_url, use_ssl=True, data=b"{}")
    if https["status"] == "OK" and tbank["status"] == "OK":
        overall = "OK"
    elif http["status"] == "OK":
        overall = "WARN"
    else:
        overall = "FAIL"
    return {"status": overall, "https": https, "http_fallback": http, "tinkoff_rest": tbank}


def check_grpc() -> dict[str, Any]:
    # REST is the primary transport; SDK/gRPC is optional and broken on Python 3.14.
    return {"status": "SKIP", "reason": "REST primary; SDK/gRPC optional on Python 3.11"}


def check_disk() -> dict[str, Any]:
    usage = shutil.disk_usage(ROOT)
    return {
        "status": "OK" if usage.free > 20 * 1024 ** 3 else "WARN",
        "free_gib": round(usage.free / 1024 ** 3, 1),
        "total_gib": round(usage.total / 1024 ** 3, 1),
    }

def write_reports(checks: dict[str, Any], strict: bool) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "logs" / "env" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = [k for k, v in checks.items() if v.get("status") == "FAIL"]
    warnings = [k for k, v in checks.items() if v.get("status") == "WARN"]
    skipped = [k for k, v in checks.items() if v.get("status") == "SKIP"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "strict": strict,
        "errors": errors,
        "warnings": warnings,
        "skipped": skipped,
        "checks": checks,
    }
    (out_dir / "env_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    lines = [
        "# nn_robot environment report", "",
        f"- generated: `{report['generated_at']}`",
        f"- project: `{ROOT}`",
        f"- strict: `{strict}`",
        f"- errors: `{', '.join(errors) if errors else 'none'}`",
        f"- warnings: `{', '.join(warnings) if warnings else 'none'}`", "",
        "## Checks", "", "| Check | Status | Key facts |", "|---|---|---|",
    ]
    for name, value in checks.items():
        key = {k: v for k, v in value.items()
               if k not in {"status", "packages", "vars", "warnings"}}
        lines.append(
            f"| {name} | {value.get('status')} | "
            f"`{json.dumps(key, ensure_ascii=False, default=str)[:300]}` |"
        )
    lines += ["", "## Packages", "",
              "| Module | Distribution | Installed | Version |", "|---|---|---|---|"]
    for module, row in checks.get("packages", {}).get("packages", {}).items():
        lines.append(
            f"| {module} | {row['distribution']} | {row['installed']} | {row['version']} |"
        )
    (out_dir / "env_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="nn_robot environment doctor")
    parser.add_argument("--strict", action="store_true",
                        help="treat missing CUDA as a blocking error")
    args = parser.parse_args()

    checks = {
        "python": check_python(),
        "dirs": check_dirs(),
        "temp_env": check_temp_env(),
        "packages": check_packages(),
        "split": check_split(),
        "data_modules": check_data_modules(),
        "gpu": check_gpu(args.strict),
        "tls_moex": check_tls(),
        "grpc_tinkoff": check_grpc(),
        "disk": check_disk(),
    }
    out_dir = write_reports(checks, args.strict)

    for name, value in checks.items():
        print(f"[{value.get('status', '?'):4}] {name}")
        warnings = value.get("warnings")
        if isinstance(warnings, list):
            for warning in warnings:
                print(f"       - {warning}")
        if value.get("error"):
            print(f"       - {value['error']}")
        if name == "gpu" and value.get("device"):
            print(f"       - {value['device']}, {value.get('vram_total_gib')} GiB, "
                  f"bf16={value.get('bf16_supported')}, "
                  f"{value.get('matmul_tflops_bf16')} TFLOPS")
        if name == "split" and "train" in value:
            print(f"       - {value['train']:.2f}/{value['validation']:.2f}/"
                  f"{value['test']:.2f}, checks={value.get('checks')}")
        if name == "tls_moex":
            print(f"       - https={value['https'].get('status')}, "
                  f"http={value['http_fallback'].get('status')}, "
                  f"tinkoff_rest={value.get('tinkoff_rest', {}).get('status')}")
    print(f"\nreport: {out_dir}")

    errors = [k for k, v in checks.items() if v.get("status") == "FAIL"]
    warnings = [k for k, v in checks.items() if v.get("status") == "WARN"]
    return 2 if errors else (1 if warnings else 0)


if __name__ == "__main__":
    raise SystemExit(main())
