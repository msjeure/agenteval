from .retail import ENVS as _RETAIL

ENVS = {**_RETAIL}


def make_env(name: str):
    if name not in ENVS:
        raise ValueError(f"unknown env {name!r}; known: {sorted(ENVS)}")
    return ENVS[name]()
