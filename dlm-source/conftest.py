from pathlib import Path

ROOT = Path(__file__).resolve().parent
collect_ignore_glob = []


def pytest_configure(config):
    root = Path(str(config.rootdir)).resolve()
    collect_ignore_glob.clear()
    if root == ROOT or ROOT in root.parents:
        from integration.source_tree import activate

        activate(xgrammar=True)
    else:
        # Root dInfer discovery must not load this optional runtime or its tests.
        collect_ignore_glob.append("*")
