"""Legacy physics modules of the retired 50 mT concept.

The package re-exports nothing: import a name from its module
(``from nv_maser.physics.cavity import compute_full_threshold``), so that
deleting one physics module never breaks an import of another. Which package
of the rebuild replaces which module is recorded in ``tests/known_legacy``.
"""

__all__: list[str] = []
