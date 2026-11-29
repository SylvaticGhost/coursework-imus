"""Registry of the compared policies and their control parameters θ (k for push, f for pull)."""

from __future__ import annotations

from dataclasses import replace

from ..config import Config
from ..policies.base import Policy
from ..policies.pull import Pull
from ..policies.push import Push

# policy name -> (config section, parameter θ, class)
POLICIES: dict[str, tuple[str, str, type[Policy]]] = {
    "push": ("push", "k", Push),
    "pull": ("pull", "f", Pull),
}


def policy_spec(name: str) -> tuple[str, str, type[Policy]]:
    try:
        return POLICIES[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; expected one of {sorted(POLICIES)}") from None


def with_theta(cfg: Config, name: str, theta: float | None) -> Config:
    """`cfg` with the control parameter of policy `name` set to θ (a modified copy)."""
    section, parameter, _ = policy_spec(name)
    return replace(cfg, **{section: replace(getattr(cfg, section), **{parameter: theta})})


def make_policy(cfg: Config, name: str) -> Policy:
    """The policy object for `cfg` (raises `ValueError` while its parameters are not set)."""
    return policy_spec(name)[2](cfg)
