"""Synthetic pure-Python checkpoint derivation fixture."""
SCHEMA = "sparkring-derivation/v1"


def apply_transform(base_config):
    return {**base_config, "fixture_derived": True}
