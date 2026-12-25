"""scripts/guard.sh fails on each planted violation and passes a clean tree.

Planted strings are assembled at run time so this file itself never matches the guard.
"""

import subprocess
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parent.parent / "scripts" / "guard.sh"
AT = "@"
PLANTS = {
    "broker SDK import": ("engine/x.py", "import " + "alpaca_trade_api as tradeapi\n"),
    "order endpoint": ("tests/x.py", "URL = '/v2/" + "orders'\n"),
    "order call": ("engine/x.py", "api.submit" + "_order(symbol='X')\n"),
    "http client in engine": ("engine/x.py", "import " + "requests\n"),
    "urllib in engine": ("engine/x.py", "from urllib" + ".request import urlopen\n"),
    "email": ("notes.md", "contact: someone" + AT + "example.org\n"),
    "aws key": ("conf.txt", "AKIA" + "ABCDEFGHIJKLMNOP\n"),
    "assigned secret": ("engine/x.py", "api_key = '" + "abcd1234efgh5678'\n"),
    "user agent": ("engine/x.py", "HEADERS = {'User-" + "Agent': 'x'}\n"),
}


def _run(root):
    return subprocess.run(["bash", str(GUARD), str(root)], capture_output=True, text=True)


def _tree(tmp_path):
    (tmp_path / "engine").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "engine" / "ok.py").write_text("import pandas as pd\nfrom engine import x\n")
    return tmp_path


def test_clean_tree_passes(tmp_path):
    res = _run(_tree(tmp_path))
    assert res.returncode == 0, res.stdout
    assert "guard: clean" in res.stdout


@pytest.mark.parametrize("name", sorted(PLANTS))
def test_planted_violation_fails(tmp_path, name):
    root = _tree(tmp_path)
    rel, text = PLANTS[name]
    (root / rel).write_text(text)
    res = _run(root)
    assert res.returncode == 1, (name, res.stdout)
    assert "GUARD FAIL" in res.stdout


TOOLS_PLANTS = {  # tools/ gets the same network, SDK and order-endpoint checks as engine/
    "http client in tools": "import " + "requests\n",
    "urllib in tools": "from urllib" + ".request import urlopen\n",
    "socket in tools": "import " + "socket\n",
    "twelvedata sdk in tools": "from " + "twelvedata import TDClient\n",
    "urlopen call in tools": "data = url" + "open(u)\n",
    "broker SDK in tools": "import " + "ccxt\n",
    "order endpoint in tools": "URL = '/v2/" + "orders'\n",
}


@pytest.mark.parametrize("name", sorted(TOOLS_PLANTS))
def test_planted_violation_in_tools_fails(tmp_path, name):
    root = _tree(tmp_path)
    (root / "tools" / "td_convert").mkdir(parents=True)
    (root / "tools" / "td_convert" / "x.py").write_text(TOOLS_PLANTS[name])
    res = _run(root)
    assert res.returncode == 1, (name, res.stdout)
    assert "GUARD FAIL" in res.stdout


def test_clean_tools_dir_passes(tmp_path):
    root = _tree(tmp_path)
    (root / "tools").mkdir()
    (root / "tools" / "ok.py").write_text("import json\nimport subprocess\n")
    assert _run(root).returncode == 0


def _pinned_spec(root, body, listed="spec.md"):
    """A folder with a SHA256SUMS that pins `listed`: no reason to skip it."""
    import hashlib

    d = root / "docs" / "specs" / "old"
    d.mkdir(parents=True)
    (d / "spec.md").write_text(body)
    digest = hashlib.sha256((d / listed).read_bytes()).hexdigest()
    (d / "SHA256SUMS").write_text(f"{digest}  {listed}\n")
    return d


@pytest.mark.parametrize("rel", [".hidden/x.md", "docs/specs/old/spec.md",
                                 "docs/result.md", "README.md",
                                 "NOTES.md"])  # fmt: skip
def test_email_fails_in_any_folder_and_in_root_md_files(tmp_path, rel):
    # no exemption anywhere
    root = _tree(tmp_path)
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text("vendor support: help" + AT + "vendor.example\n")
    res = _run(root)
    assert res.returncode == 1 and "email address" in res.stdout


def test_unlisted_file_in_the_old_pinned_folder_fails(tmp_path):
    root = _tree(tmp_path)
    d = _pinned_spec(root, "clean text\n")  # SHA256SUMS matches spec.md
    (d / "extra.md").write_text("contact: x" + AT + "vendor.example\n")  # unlisted
    res = _run(root)
    assert res.returncode == 1 and "email address" in res.stdout


def test_edited_copy_with_a_re_pinned_sha256sums_fails(tmp_path):
    root = _tree(tmp_path)
    _pinned_spec(root, "text\nsupport: help" + AT + "vendor.example\n")  # re-pinned
    res = _run(root)
    assert res.returncode == 1 and "email address" in res.stdout


def test_http_import_allowed_outside_engine(tmp_path):
    root = _tree(tmp_path)
    (root / "tests" / "x.py").write_text("import " + "socket\n")
    assert _run(root).returncode == 0


@pytest.mark.parametrize("folder", ["agent", "dashboard", "ontivum"])
@pytest.mark.parametrize("name", sorted(TOOLS_PLANTS))
def test_agent_and_dashboard_get_the_same_checks(tmp_path, folder, name):
    root = _tree(tmp_path)
    (root / folder).mkdir()
    (root / folder / "x.py").write_text(TOOLS_PLANTS[name])
    assert _run(root).returncode == 1, name


PAPER_PLANTS = {  # paper/broker.py may send orders, but only to Alpaca's paper account
    "live address": 'TRADING = "api.' + 'alpaca.markets"\n',
    "live address in capitals": 'TRADING = "API.' + 'ALPACA.MARKETS"\n',
    "another broker": 'TRADING = "api.' + 'example.com"\n',
    "whole url": 'URL = "https://' + 'localhost/x"\n',
    "broker SDK": "import " + "alpaca_trade_api\n",
}
PAPER_OK = 'TRADING = "paper-' + "api." + 'alpaca.markets"\nORDERS = "/v2/' + 'orders"\n'


@pytest.mark.parametrize("name", sorted(PAPER_PLANTS))
def test_the_paper_broker_can_name_no_other_address(tmp_path, name):
    root = _tree(tmp_path)
    (root / "paper").mkdir()
    file = root / "paper" / "broker.py"
    file.write_text(PAPER_OK + "import " + "urllib.request\n")
    assert _run(root).returncode == 0, _run(root).stdout
    file.write_text(PAPER_OK + PAPER_PLANTS[name])
    assert _run(root).returncode == 1


@pytest.mark.parametrize("rel", ["paper/trades.py", "agent/server.py", "engine/x.py"])
def test_order_code_is_allowed_in_one_file_only(tmp_path, rel):
    root = _tree(tmp_path)
    (root / rel).parent.mkdir(exist_ok=True)
    (root / rel).write_text(PAPER_OK)
    assert _run(root).returncode == 1


@pytest.mark.parametrize("rel", ["engine/x.py", "tools/x.py", "agent/blind.py", "agent/team.py",
                                 "agent/board.py"])  # fmt: skip
def test_a_test_result_cannot_depend_on_paper_trades(tmp_path, rel):
    root = _tree(tmp_path)
    (root / rel).parent.mkdir(exist_ok=True)
    for line in ("from paper import trades\n", "    import paper.trades\n"):
        (root / rel).write_text(line)
        assert _run(root).returncode == 1
    (root / rel).write_text("")
    (root / "agent").mkdir(exist_ok=True)
    (root / "agent" / "server.py").write_text("from paper import tools\n")
    assert _run(root).returncode == 0


def test_only_the_public_data_client_may_open_a_connection(tmp_path):
    root = _tree(tmp_path)
    (root / "agent").mkdir()
    (root / "agent" / "public_data.py").write_text(TOOLS_PLANTS["urllib in tools"])
    assert _run(root).returncode == 0
    (root / "agent" / "public_data.py").write_text(TOOLS_PLANTS["broker SDK in tools"])
    assert _run(root).returncode == 1
