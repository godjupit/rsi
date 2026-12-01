"""Load the private endpoint and the MiMo model settings for both roles."""

import re
from pathlib import Path
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "examples/model_profiles/mimo_flash_pro_low.yaml"


def mimo_overrides():
    """Supply both model roles with the credentials for the MiMo route in .env."""
    values = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(miurl|api-key)\s*[:=]\s*(.*?)\s*", line, re.I)
        if match:
            values[match[1].lower()] = match[2].strip("\"'")
    if not values.get("miurl") or not values.get("api-key"):
        raise ValueError("Set both miurl and api-key in the project .env")
    base = values["miurl"].rstrip("/").removesuffix("/chat/completions")
    url = urlsplit(base)
    if (
        url.scheme not in ("https", "http")
        or not url.hostname
        or url.query
        or url.fragment
    ):
        raise ValueError("miurl must be an HTTP(S) API base URL")
    if not base.endswith("/v1"):
        base += "/v1"

    profile = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    for role in (profile["agent"], profile["algorithm"]["worker"]):
        role["llm"].update(base_url=base, api_key=values["api-key"])
    return profile
