"""Tests for subprocess_runner environment propagation."""

import os
import sys

from amplisentinel.ext import make_subprocess_runner, subprocess_runner


def test_make_subprocess_runner_propagates_custom_env():
    env = dict(os.environ)
    env["AMPLISENTINEL_PROPAGATED_VAR"] = "bioinfo_ok_42"
    runner = make_subprocess_runner(env)
    res = runner([sys.executable, "-c", "import os; print(os.environ.get('AMPLISENTINEL_PROPAGATED_VAR', ''))"])
    assert res.returncode == 0
    assert res.stdout.decode("utf-8").strip() == "bioinfo_ok_42"


def test_subprocess_runner_direct_env_override():
    env = dict(os.environ)
    env["AMPLISENTINEL_DIRECT_ENV"] = "direct_ok"
    res = subprocess_runner(
        [sys.executable, "-c", "import os; print(os.environ.get('AMPLISENTINEL_DIRECT_ENV', ''))"],
        env=env,
    )
    assert res.returncode == 0
    assert res.stdout.decode("utf-8").strip() == "direct_ok"
