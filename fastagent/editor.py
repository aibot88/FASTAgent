import difflib
import os
import tempfile
from pathlib import Path
from fastagent.config import is_sensitive_path


def _resolve_scoped_path(raw_path: str, workspace_root: Path) -> tuple[Path | None, str | None]:
    clean = str(raw_path or "").strip()
    if not clean:
        return None, "invalid_path"
    root = workspace_root.expanduser().resolve()
    try:
        p = Path(clean).expanduser()
        candidate = (root / p).resolve() if not p.is_absolute() else p.resolve()
    except (OSError, RuntimeError, ValueError):
        return None, "invalid_path"
    if not candidate.is_relative_to(root):
        return None, "outside_workspace"
    if ".git" in candidate.parts or is_sensitive_path(candidate):
        return None, "denied_sensitive"
    return candidate, None


def _make_diff(rel_path: str, before: str, after: str, max_chars: int = 4000) -> str:
    diff_text = "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    if len(diff_text) > max_chars:
        return diff_text[:max_chars] + "\n... [diff truncated]"
    return diff_text


def _atomic_write_text(path: Path, text: str) -> None:
    tmp: Path | None = None
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(text)
        tmp = Path(f.name)
    try:
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def edit_file_scoped(
    path: str,
    target: str,
    replacement: str,
    workspace_root: Path,
    replace_all: bool = False,
    max_file_bytes: int = 524288,
) -> dict:
    resolved, err = _resolve_scoped_path(path, workspace_root)
    if err or resolved is None:
        return {"status": err or "invalid_path", "path": path}
    if not resolved.exists():
        return {"status": "missing", "path": str(resolved)}
    if not resolved.is_file():
        return {"status": "not_file", "path": str(resolved)}
    try:
        raw_bytes = resolved.read_bytes()
    except OSError:
        return {"status": "read_error", "path": str(resolved)}
    if len(raw_bytes) > max_file_bytes:
        return {"status": "file_too_large", "path": str(resolved)}
    if b"\x00" in raw_bytes:
        return {"status": "binary_skipped", "path": str(resolved)}
    if not target:
        return {"status": "empty_target", "path": str(resolved)}
    before = raw_bytes.decode("utf-8", errors="replace")
    occ = before.count(target)
    if occ == 0:
        return {"status": "target_not_found", "path": str(resolved)}
    if occ > 1 and not replace_all:
        return {"status": "ambiguous_target", "occurrences": occ, "path": str(resolved)}
    after = before.replace(target, replacement) if replace_all else before.replace(target, replacement, 1)
    try:
        _atomic_write_text(resolved, after)
    except OSError:
        return {"status": "write_error", "path": str(resolved)}
    rel = str(resolved.relative_to(workspace_root.expanduser().resolve()))
    return {
        "status": "ok",
        "action": "edit",
        "path": str(resolved),
        "rel_path": rel,
        "replacements": occ if replace_all else 1,
        "diff": _make_diff(rel, before, after),
    }


def write_file_scoped(
    path: str,
    content: str,
    workspace_root: Path,
    overwrite: bool = True,
    max_file_bytes: int = 524288,
) -> dict:
    resolved, err = _resolve_scoped_path(path, workspace_root)
    if err or resolved is None:
        return {"status": err or "invalid_path", "path": path}
    root = workspace_root.expanduser().resolve()
    encoded = content.encode("utf-8")
    if len(encoded) > max_file_bytes:
        return {"status": "file_too_large", "path": str(resolved)}
    try:
        parent_resolved = resolved.parent.resolve()
    except (OSError, RuntimeError, ValueError):
        return {"status": "invalid_path", "path": str(resolved)}
    if not parent_resolved.is_relative_to(root):
        return {"status": "outside_workspace", "path": str(resolved)}
    if resolved.is_dir():
        return {"status": "is_directory", "path": str(resolved)}
    existed = resolved.exists()
    if existed and not overwrite:
        return {"status": "already_exists", "path": str(resolved)}
    before = ""
    if existed:
        try:
            raw_bytes = resolved.read_bytes()
        except OSError:
            return {"status": "read_error", "path": str(resolved)}
        if b"\x00" in raw_bytes:
            return {"status": "binary_skipped", "path": str(resolved)}
        before = raw_bytes.decode("utf-8", errors="replace")
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(resolved, content)
    except OSError:
        return {"status": "write_error", "path": str(resolved)}
    rel = str(resolved.relative_to(root))
    return {
        "status": "ok",
        "action": "write",
        "created": not existed,
        "path": str(resolved),
        "rel_path": rel,
        "bytes": len(encoded),
        "diff": _make_diff(rel, before, content),
    }


resolve_scoped_path = _resolve_scoped_path
make_diff = _make_diff
