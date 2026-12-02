"""Other names that select an installer profile, and the profile ID each stands for.

This module imports nothing outside the standard library (via ``recipe_source``),
so the profile generator (``scripts/generate_profiles.py``) and the host CLI
(``runtime/host/models.py``) share one table without the generator importing the
installer. Alias mappings are loaded dynamically from the active recipe
repository's ``recipes.json``.
"""
from __future__ import annotations

from runtime.common import recipe_source

ALIASES = recipe_source.LiveRecipeMap(lambda src: src.aliases())


def canonical(value, *, source=None):
    """The profile ID that ``value`` selects: the ID that an alias of ALIASES stands for, else ``value``."""
    mapping = ALIASES if source is None else recipe_source.as_source(source).aliases()
    return mapping.get(value, value)
