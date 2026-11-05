"""Shared factored runtime; import the required solver module explicitly.

The public application API lives in dconstrain. Keeping this namespace light
allows CPU compilation to import reduction plans without loading every solver.
"""
