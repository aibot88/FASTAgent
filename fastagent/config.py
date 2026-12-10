import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = {
    "max_raw_bytes": 40000,
    "max_file_bytes": 524288,
    "max_batch_bytes": 2097152,
    "max_files_per_batch": 50,
    "rg_command": "rg",
    "agy_command": "agy",
    "telemetry": {
        "enabled": True,
        "debug_trace": True,
        "max_traces": 80,
        "logs_dir": "logs",
    },
    "llm": {
        "enabled": True,
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-flash",
        "decision_effort": "low",
        "worker_effort": "max",
        "decision_max_tokens": 2048,
        "worker_max_tokens": 16384,
        "min_confidence": 0.7,
        "max_result_chars": 40000,
        "api_key_env": "FASTAGENT_API_KEY",
        "fallback_api_key_env": "DEEPSEEK_API_KEY",
        "keychain_service": "fastagent-deepseek",
        "opencode_db_path": "",
        "opencode_integration_id": "",
        "api_key": "",
        "proxy": "",
        "max_concurrency": 6,
        "max_agent_turns": 10,
        "chunk_chars": 24000,
        "timeout_seconds": 180,
        "total_timeout_seconds": 240,
        "allow_local_http": False,
    },
}

SENSITIVE_DIRS = {".ssh", ".aws", ".gnupg", ".kube"}
SENSITIVE_FILES = {
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "mcp_config.json",
    "auth.json",
    "credentials.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
}
ALLOWED_ENV_FILES = {".env.example", ".env.sample", ".env.template"}
SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> dict:
    env_path = (os.environ.get("FASTAGENT_CONFIG", "") or os.environ.get("FASTAGENT_CONFIG", "")).strip()
    if env_path:
        path = Path(env_path).expanduser().resolve()
    elif (ROOT / "config.local.json").exists():
        path = ROOT / "config.local.json"
    else:
        path = ROOT / "config.example.json"
    if not path.exists():
        return copy.deepcopy(DEFAULT_CONFIG)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        return copy.deepcopy(DEFAULT_CONFIG)
    return _deep_merge(DEFAULT_CONFIG, loaded)


def is_sensitive_path(path: Path) -> bool:
    parts = set(path.parts)
    if parts & SENSITIVE_DIRS:
        return True
    name = path.name.lower()
    if name in SENSITIVE_FILES:
        return True
    if name.startswith(".env.") and name not in ALLOWED_ENV_FILES:
        return True
    if name.endswith(SENSITIVE_SUFFIXES):
        return True
    return False
