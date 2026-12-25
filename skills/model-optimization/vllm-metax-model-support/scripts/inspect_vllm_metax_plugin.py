#!/usr/bin/env python3
"""Inspect a vLLM-MetaX checkout or installed vllm_metax package and emit a structured plugin inventory.

Stdlib only. Read-only: parses source files directly without importing torch or
initializing a GPU, so it works on CPU-only developer hosts as well as MetaX boxes.

Usage:
  python3 inspect_vllm_metax_plugin.py --root /path/to/vLLM-metax [--format markdown|json] [--output out.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ATTN_REG_RE = re.compile(
    r"register_(?:mla_prefill_)?backend\s*\((.*?)\)", re.DOTALL
)
BACKEND_ENUM_RE = re.compile(r"(?:AttentionBackendEnum|MLAPrefillBackendEnum)\.([A-Z0-9_]+)")
CLASS_PATH_RE = re.compile(r'class_path\s*=\s*["\']([^"\']+)["\']')
ENV_KEY_RE = re.compile(r'["\']([A-Z][A-Z0-9_]+)["\']\s*:\s*lambda\b')
PATCH_DEC_RE = re.compile(r"@patch\(\s*([^)]+)\)")
SUPPORTED_QUANT_RE = re.compile(
    r"supported_quantization\s*(?::[^=]+)?=\s*\[(.*?)\]", re.DOTALL
)
QUOTED_STR_RE = re.compile(r'["\']([^"\']+)["\']')


def resolve_pkg_dir(root: Path) -> tuple[Path, Path]:
    """Return (repo_or_parent_root, vllm_metax_pkg_dir)."""
    if (root / "vllm_metax").is_dir():
        return root, root / "vllm_metax"
    if root.name == "vllm_metax" and (root / "__init__.py").is_file():
        return root.parent, root
    raise SystemExit(f"Could not find vllm_metax package under {root}")


def parse_attention_backends(pkg_dir: Path) -> list[dict[str, str]]:
    reg_file = pkg_dir / "v1" / "attention" / "registry.py"
    if not reg_file.is_file():
        return []
    text = reg_file.read_text(encoding="utf-8", errors="replace")
    out = []
    for m in ATTN_REG_RE.finditer(text):
        body = m.group(1)
        bm = BACKEND_ENUM_RE.search(body)
        cm = CLASS_PATH_RE.search(body)
        if bm and cm:
            kind = "mla_prefill" if "register_mla_prefill_backend" in m.group(0) else "attention"
            out.append({"kind": kind, "backend": bm.group(1), "class_path": cm.group(1)})
    return out


def parse_env_vars(pkg_dir: Path) -> list[dict[str, Any]]:
    env_file = pkg_dir / "envs.py"
    if not env_file.is_file():
        return []
    lines = env_file.read_text(encoding="utf-8", errors="replace").splitlines()
    out = []
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("#"):
            continue
        for m in ENV_KEY_RE.finditer(line):
            snippet = " ".join(l.strip() for l in lines[i - 1 : min(len(lines), i + 3)])
            out.append({"name": m.group(1), "line": i, "definition": snippet[:180]})
    return out


def parse_supported_quantization(pkg_dir: Path) -> list[str]:
    plat = pkg_dir / "platform.py"
    if not plat.is_file():
        return []
    text = plat.read_text(encoding="utf-8", errors="replace")
    m = SUPPORTED_QUANT_RE.search(text)
    if not m:
        return []
    # Strip Python line comments before extracting string literals.
    cleaned = "\n".join(line.split("#", 1)[0] for line in m.group(1).splitlines())
    return QUOTED_STR_RE.findall(cleaned)


def list_py_modules(base: Path) -> list[str]:
    if not base.is_dir():
        return []
    items = []
    for p in sorted(base.rglob("*.py")):
        if "__pycache__" in p.parts or p.name == "__init__.py":
            continue
        items.append(str(p.relative_to(base)))
    return items


def list_specs(base: Path) -> list[str]:
    if not base.is_dir():
        return []
    return [str(p.relative_to(base)) for p in sorted(base.rglob("*SPEC.md"))]


def parse_patches(pkg_dir: Path) -> list[dict[str, Any]]:
    patch_dir = pkg_dir / "patch"
    if not patch_dir.is_dir():
        return []
    patches = []
    for sub in ("bugfix", "enhancement", "models"):
        d = patch_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.py")):
            if p.name == "__init__.py" or "__pycache__" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            targets = [
                " ".join(m.group(1).split())
                for m in PATCH_DEC_RE.finditer(text)
            ]
            patches.append(
                {
                    "category": sub,
                    "file": str(p.relative_to(patch_dir)),
                    "patch_decorators": targets,
                }
            )
    return patches


def inspect_plugin(root: Path) -> dict[str, Any]:
    repo_root, pkg_dir = resolve_pkg_dir(root)
    csrc_dir = repo_root / "csrc"
    csrc_files = []
    if csrc_dir.is_dir():
        csrc_files = [
            str(p.relative_to(csrc_dir))
            for p in sorted(csrc_dir.rglob("*"))
            if p.is_file() and p.suffix in {".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp"}
        ]
    return {
        "root": str(repo_root.resolve()),
        "package_dir": str(pkg_dir.resolve()),
        "supported_quantization": parse_supported_quantization(pkg_dir),
        "attention_backends": parse_attention_backends(pkg_dir),
        "env_vars": parse_env_vars(pkg_dir),
        "registry": {
            "custom_ops": list_py_modules(pkg_dir / "registry" / "custom_ops"),
            "linear_kernels": list_py_modules(pkg_dir / "registry" / "linear_kernels"),
            "quant_config": list_py_modules(pkg_dir / "registry" / "quant_config"),
        },
        "models": {
            "modules": list_py_modules(pkg_dir / "models"),
            "specs": list_specs(pkg_dir / "models"),
        },
        "patches": parse_patches(pkg_dir),
        "csrc_file_count": len(csrc_files),
        "has_cmakelists": (repo_root / "CMakeLists.txt").is_file(),
    }


def render_markdown(inv: dict[str, Any]) -> str:
    md = [
        "# vLLM-MetaX Plugin Inventory",
        "",
        f"- Package: `{inv['package_dir']}`",
        f"- Native `csrc/` files: {inv['csrc_file_count']} (`CMakeLists.txt` present: {inv['has_cmakelists']})",
        f"- Supported quantization keys ({len(inv['supported_quantization'])}): "
        + ", ".join(f"`{q}`" for q in inv["supported_quantization"]),
        "",
        f"## Attention Backends ({len(inv['attention_backends'])})",
        "",
        "| Kind | Backend | Class Path |",
        "| --- | --- | --- |",
    ]
    for b in inv["attention_backends"]:
        md.append(f"| {b['kind']} | `{b['backend']}` | `{b['class_path']}` |")

    md += [
        "",
        "## Registry",
        "",
        f"- `custom_ops`: {', '.join(f'`{x}`' for x in inv['registry']['custom_ops']) or 'none'}",
        f"- `linear_kernels`: {', '.join(f'`{x}`' for x in inv['registry']['linear_kernels']) or 'none'}",
        f"- `quant_config`: {', '.join(f'`{x}`' for x in inv['registry']['quant_config']) or 'none'}",
        "",
        f"## Models ({len(inv['models']['modules'])} modules, {len(inv['models']['specs'])} SPEC.md)",
        "",
        f"- Specs: {', '.join(f'`{s}`' for s in inv['models']['specs']) or 'none'}",
        "",
        f"## Runtime Patches ({len(inv['patches'])})",
        "",
        "| Category | File | `@patch` targets |",
        "| --- | --- | --- |",
    ]
    for p in inv["patches"]:
        targets = "; ".join(f"`{t}`" for t in p["patch_decorators"][:4]) or "(module/import side-effect)"
        md.append(f"| {p['category']} | `{p['file']}` | {targets} |")

    md += [
        "",
        f"## MetaX Environment Variables ({len(inv['env_vars'])})",
        "",
        "| Variable | Line |",
        "| --- | ---: |",
    ]
    for ev in inv["env_vars"]:
        md.append(f"| `{ev['name']}` | {ev['line']} |")
    md.append("")
    return "\n".join(md)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="path to vLLM-metax repo or vllm_metax package dir")
    ap.add_argument("--format", choices=["json", "markdown"], default="json")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    inv = inspect_plugin(Path(args.root))
    text = json.dumps(inv, indent=2, ensure_ascii=False) + "\n" if args.format == "json" else render_markdown(inv)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
