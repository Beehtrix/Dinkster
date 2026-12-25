"""Frontend origins derived from independently owned network listeners."""

from __future__ import annotations


def listener_origins(
    addresses: tuple[str, ...], port: int, *, secure: bool = False
) -> tuple[str, ...]:
    """Frontend authorities from owned listeners, never HTTP request metadata."""
    origins: list[str] = []
    for address in addresses:
        address = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(address, address)
        names = (address, "localhost") if address in {"127.0.0.1", "::1"} else (address,)
        for name in names:
            host = f"[{name}]" if ":" in name else name
            suffix = "" if port == (443 if secure else 80) else f":{port}"
            origins.append(f"{'https' if secure else 'http'}://{host}{suffix}")
    return tuple(dict.fromkeys(origins))
