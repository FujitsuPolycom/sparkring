"""Bounded management grammar shared by the dashboard and privileged helper; offline."""
import pytest

from runtime.common import image_lock
from runtime.host import action_commands

REVIEW = "a" * 64


@pytest.mark.parametrize("transport", ("libsircl", "sircl", "prepared", "nccl"))
def test_install_accepts_every_supported_transport_including_libsircl(transport):
    request = {
        "action": "install",
        "on": "0-3",
        "profile": "deepseek-v41-flash-tp4",
        "options": {"transport": transport},
    }
    plan_argv = action_commands.command(request)
    assert plan_argv == [
        "install", "--profile", "deepseek-v41-flash-tp4", "--on", "0-3",
        "--transport", transport, "--plan", "--json",
    ]
    assert action_commands.allowed(plan_argv)

    exec_argv = action_commands.command(request, review=REVIEW)
    assert exec_argv == [
        "install", "--profile", "deepseek-v41-flash-tp4", "--on", "0-3",
        "--transport", transport, "--yes", "--json", "--review", REVIEW,
    ]
    assert action_commands.allowed(exec_argv)


def test_transport_option_covers_all_image_lock_transports_and_nccl():
    validator = action_commands.OPTIONS["transport"]
    for name in (*image_lock.TRANSPORTS, "nccl"):
        assert validator(name), name


@pytest.mark.parametrize("bad_transport", ("", "gloo", "mpi", "libsircl;id", "LIBSIRCL", "../libsircl"))
def test_unknown_or_malformed_transports_are_rejected(bad_transport):
    request = {
        "action": "install",
        "on": "0-1",
        "profile": "qwen38-flash-next-tp2",
        "options": {"transport": bad_transport},
    }
    with pytest.raises(ValueError, match="Invalid transport"):
        action_commands.command(request)
    argv = [
        "install", "--profile", "qwen38-flash-next-tp2", "--on", "0-1",
        "--transport", bad_transport, "--plan", "--json",
    ]
    assert not action_commands.allowed(argv)


def test_allowed_enforces_canonical_order_and_rejects_duplicate_transport():
    duplicate = [
        "install", "--profile", "qwen38-flash-next-tp2", "--on", "0-1",
        "--transport", "libsircl", "--transport", "sircl", "--plan", "--json",
    ]
    assert not action_commands.allowed(duplicate)
    reordered = [
        "install", "--profile", "qwen38-flash-next-tp2", "--on", "0-1",
        "--transport", "libsircl", "--checkpoint", "csf", "--plan", "--json",
    ]
    assert not action_commands.allowed(reordered)
    canonical = action_commands.command({
        "action": "install",
        "on": "0-1",
        "profile": "qwen38-flash-next-tp2",
        "options": {"transport": "libsircl", "checkpoint": "csf"},
    })
    assert action_commands.allowed(canonical)
