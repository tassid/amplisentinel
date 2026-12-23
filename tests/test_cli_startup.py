"""The command line starts without loading the analysis modules."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from amplisentinel import choices, cli, mixs_export, submission
from amplisentinel.lazy import LazyModule


def test_status_does_not_load_pandas_scipy_or_matplotlib(tmp_path) -> None:
    ws = tmp_path / "ws"
    assert cli.main(["new", str(ws), "--name", "start"]) == 0
    code = (
        "import json, sys\n"
        "from amplisentinel import cli\n"
        f"assert cli.main(['-w', {str(ws)!r}, 'status']) == 0\n"
        "heavy = ('numpy', 'pandas', 'scipy', 'skbio', 'matplotlib')\n"
        "print(json.dumps([m for m in heavy if m in sys.modules]))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout.splitlines()[-1]) == []


def test_package_names_are_the_keys_of_the_package_tables() -> None:
    assert choices.MIXS_EXPORT_PACKAGE_NAMES == tuple(mixs_export.MIXS_PACKAGES)
    assert choices.SUBMISSION_PACKAGE_NAMES == tuple(submission.SUBMISSION_PACKAGES)


def test_lazy_module_reads_and_sets_attributes_of_the_real_module() -> None:
    from amplisentinel import diversity

    lazy = LazyModule("diversity")
    assert lazy.run_beta is diversity.run_beta
    assert "amplisentinel.diversity" in repr(lazy)
    assert lazy.BETA_METRICS == choices.DIVERSITY_BETA_METRICS
    lazy.only_for_this_test = 1
    assert diversity.only_for_this_test == 1
    del lazy.only_for_this_test
    assert not hasattr(diversity, "only_for_this_test")
    with pytest.raises(AttributeError):
        _ = lazy.does_not_exist


def test_lazy_module_can_be_used_first_by_several_threads() -> None:
    code = (
        "from concurrent.futures import ThreadPoolExecutor\n"
        "from amplisentinel.lazy import LazyModule\n"
        "lazy = LazyModule('metadata_check')\n"
        "with ThreadPoolExecutor(8) as pool:\n"
        "    mods = list(pool.map(lambda _: id(lazy.__dict__['_lazy_name']) and lazy.__name__, range(8)))\n"
        "assert set(mods) == {'amplisentinel.metadata_check'}\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(lambda _: LazyModule("permdisp").run_permdisp, range(4)))) == 1
