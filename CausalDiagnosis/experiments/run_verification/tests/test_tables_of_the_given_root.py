"""The rule of the generated tables of the record check (code_identity.tables_reasons and record_reasons) reads the tree it was
given: on stand-in trees under tmp_path, each with a tables check of its own that names its tree and its arguments and fails, a
root that is given wins over run_data.ROOT, no root reads run_data.ROOT as it stands at the call, record_reasons hands its root to
the rule, and an asset id reaches the check of the given tree. No test names a real table, asset or preset."""
import itertools

from CausalDiagnosis.experiments.run_verification.run_ledger import code_identity as identity
from CausalDiagnosis.experiments.run_verification.run_ledger import run_data

CHECK = ("CausalDiagnosis", "experiments", "cluster_runs", "precompute_grid_tables.py")  # the tables check, from the root of a tree
MARK = "TABLES_MISSING"
STAND_IN = f"""import sys
print({MARK!r}, {{name!r}}, *sys.argv[1:])
sys.exit(3)
"""


def _tree(tmp_path, name):
    """A tree whose tables check prints one line that begins with the mark, names the tree and its own arguments, and ends with a
    status other than 0; every folder of the package path holds an __init__.py, so the package of the tree wins on the path."""
    root = tmp_path / name
    folder = root.joinpath(*CHECK[:-1])
    folder.mkdir(parents=True)
    for depth in range(1, len(CHECK)):
        (root.joinpath(*CHECK[:depth]) / "__init__.py").write_text("", encoding="utf-8")
    (folder / CHECK[-1]).write_text(STAND_IN.format(name=name), encoding="utf-8")
    return root


def _line(name, *args):
    return " ".join([MARK, name, "--check", *args])


def _named(reasons, name):
    return [reason for reason in reasons if reason.startswith(MARK) and reason.split()[1] == name]


def test_a_given_root_wins_over_the_root_of_run_data(tmp_path, monkeypatch):
    trees = {name: _tree(tmp_path, name) for name in ("tree_a", "tree_b", "tree_c")}
    for (first, a), (second, b) in itertools.permutations(trees.items(), 2):
        monkeypatch.setattr(run_data, "ROOT", b)
        assert identity.tables_reasons(root=a) == [_line(first)]
        monkeypatch.setattr(run_data, "ROOT", a)
        assert identity.tables_reasons(root=b) == [_line(second)]


def test_without_a_root_the_tree_is_the_one_run_data_names_at_the_call(tmp_path, monkeypatch):
    for name in ("tree_a", "tree_b"):
        monkeypatch.setattr(run_data, "ROOT", _tree(tmp_path, name))
        assert identity.tables_reasons() == [_line(name)]


def test_the_record_check_hands_its_root_to_the_rule_of_the_tables(tmp_path, monkeypatch):
    a, b = _tree(tmp_path, "tree_a"), _tree(tmp_path, "tree_b")
    monkeypatch.setattr(run_data, "ROOT", b)
    reasons = identity.record_reasons(root=a)
    assert _named(reasons, "tree_a") == [_line("tree_a")] and _named(reasons, "tree_b") == []
    without = identity.record_reasons(root=a, tables=False)
    assert _named(without, "tree_a") == [] and _named(without, "tree_b") == []


def test_an_asset_id_reaches_the_check_of_the_given_tree(tmp_path, monkeypatch):
    a, b = _tree(tmp_path, "tree_a"), _tree(tmp_path, "tree_b")
    monkeypatch.setattr(run_data, "ROOT", b)
    assert identity.tables_reasons("made_up_asset", root=a) == [_line("tree_a", "--asset", "made_up_asset")]
