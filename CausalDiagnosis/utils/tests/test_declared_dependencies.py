"""The third-party packages of the package are declared: every import statement of every .py file under CausalDiagnosis/,
tests included and at any depth (inside a function or a try too), names a module of the standard library, a module of the
fork (a top-level name of its root or of src/), or a distribution that the declaration of the file's run environment holds.
That declaration is the inline script header of a script that carries one; pyproject.toml with any of its groups, or the
requirements file of the training environment, for a file of the file list training; pyproject.toml with any of its groups
for every other file. Only import statements are read: a script held in a string and run by another interpreter, and a probe
such as importlib.util.find_spec, are not."""
import ast
import re
import sys
import tomllib
import warnings
from importlib import metadata

from CausalDiagnosis.experiments.run_verification.run_identity_file_lists import CODE_LISTS, excluded, lists_of
from CausalDiagnosis.utils.paths import CLUSTER_JOBS, PACKAGE, ROOT, SRC

TRAINING_LIST = "training"  # the file list of the run identity whose files run in the training environment
TRAINING_REQUIREMENTS = CLUSTER_JOBS.relative_to(ROOT) / "0_setup" / "requirements-train.txt"
# The import names of declared distributions that differ from the distribution's name, for an interpreter that does not hold
# the distribution (an optional group is not installed by default); each is the top-level package of the distribution's wheel.
IMPORT_NAMES = {"openenv-core": ("openenv",)}
# The reference regular expression of the inline script metadata specification.
SCRIPT_HEADER = re.compile(r"(?m)^# /// (?P<type>[a-zA-Z0-9-]+)$\s(?P<content>(^#(| .*)$\s)+)^# ///$")


def _normalized(name):
    """A distribution name in the normalized form of the packaging specifications."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _names(requirements):
    """The normalized distribution names of requirement strings (a name, then extras, a version or markers)."""
    return {_normalized(re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement).group(1)) for requirement in requirements}


def pyproject_declared(path):
    """The distributions that a pyproject.toml declares in its dependencies, its extras and any of its dependency groups."""
    pyproject = tomllib.loads(path.read_text(encoding="utf-8"))
    project = pyproject["project"]
    return _names([*project.get("dependencies", []), *(r for rs in project.get("optional-dependencies", {}).values() for r in rs),
                   *(r for rs in pyproject.get("dependency-groups", {}).values() for r in rs if isinstance(r, str))])


def requirements_declared(path):
    """The distributions of a requirements file, one requirement per line."""
    return _names(line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.lstrip().startswith("#"))


def header_declared(text):
    """The distributions of the inline script header of a module, or None when it carries none."""
    blocks = [block for block in SCRIPT_HEADER.finditer(text) if block.group("type") == "script"]
    if not blocks:
        return None
    lines = blocks[0].group("content").splitlines(keepends=True)
    return _names(tomllib.loads("".join(line[2:] if line.startswith("# ") else line[1:] for line in lines)).get("dependencies", []))


def imported(tree):
    """(line, top-level name) of every absolute import statement of a module, at any depth."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from ((node.lineno, alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module.split(".")[0]


def providers(installed):
    """Each top-level import name with the normalized distributions that provide it: the metadata of this interpreter, and
    IMPORT_NAMES for a declared distribution it may not hold."""
    found = {name: {_normalized(d) for d in dists} for name, dists in installed.items()}
    for distribution, names in IMPORT_NAMES.items():
        for name in names:
            found.setdefault(name, set()).add(distribution)
    return found


def undeclared(root=ROOT):
    """{distribution: [path:line, ...]} of every import of a file under the package of the root that names a distribution the
    declaration of the file's run environment does not hold; an import name no distribution of this interpreter provides
    stands for the distribution of its own name."""
    declared = pyproject_declared(root / "pyproject.toml")
    training = declared | requirements_declared(root / TRAINING_REQUIREMENTS)
    local = {p.stem if p.suffix == ".py" else p.name for folder in (root, root / SRC.relative_to(ROOT)) for p in folder.iterdir()
             if p.is_dir() or p.suffix == ".py"}
    provided = providers(metadata.packages_distributions())
    found = {}
    for path in sorted((root / PACKAGE.relative_to(ROOT)).rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        if excluded(relative):
            continue
        text = path.read_text(encoding="utf-8")
        header = header_declared(text)
        allowed = header if header is not None else training if TRAINING_LIST in lists_of(relative) else declared
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)  # an invalid escape in a released file of a framework is not this check's subject
            tree = ast.parse(text, filename=str(path))
        for line, name in imported(tree):
            if name in sys.stdlib_module_names or name in local:
                continue
            distributions = provided.get(name, {_normalized(name)})
            if not distributions & allowed:
                for distribution in sorted(distributions):
                    found.setdefault(distribution, []).append(f"{relative}:{line}")
    return found


def test_every_third_party_import_of_the_package_is_declared_for_its_run_environment():
    assert TRAINING_LIST in CODE_LISTS
    assert undeclared() == {}


def test_the_table_of_import_names_holds_declared_distributions_whose_import_name_differs_as_their_metadata_says():
    declared = pyproject_declared(ROOT / "pyproject.toml")
    installed = metadata.packages_distributions()
    for distribution, names in IMPORT_NAMES.items():
        assert distribution in declared and all(_normalized(name) != distribution for name in names), distribution
        provided = {name for name, dists in installed.items() if distribution in {_normalized(d) for d in dists}}
        assert not provided or set(names) <= provided, (distribution, sorted(provided))


def test_a_planted_import_fails_by_the_declaration_of_its_files_run_environment(tmp_path):
    """On a copy of the declarations: an import that no declaration holds fails in a module of utils, inside a function and a
    try too; a package of the training environment alone fails in utils and passes in a file of the list training; a script's
    header is its whole declaration; the standard library, the fork, relative imports and the excluded outputs pass."""
    for path in ("pyproject.toml", TRAINING_REQUIREMENTS):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes((ROOT / path).read_bytes())
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "local_module.py").write_text("", encoding="utf-8")
    declared = pyproject_declared(tmp_path / "pyproject.toml")
    training_only = sorted(requirements_declared(tmp_path / TRAINING_REQUIREMENTS) - declared)
    assert training_only, "the training environment declares no package of its own, so the control would pass on nothing"
    nowhere, alone, kept = "planted_undeclared_package", training_only[0].replace("-", "_"), sorted(declared)[0].replace("-", "_")
    installed = providers(metadata.packages_distributions())
    assert nowhere not in installed and installed.get(alone, {training_only[0]}) == {training_only[0]}
    files = {
        "CausalDiagnosis/utils/planted.py": f"import json\nimport CausalDiagnosis.utils\nimport local_module\nfrom . import paths\n\n\ndef load():\n    try:\n        import {nowhere}.sub\n    except ImportError:\n        return None\n",
        "CausalDiagnosis/utils/training_package.py": f"from {alone} import something\n",
        "CausalDiagnosis/training/train_lora.py": f"import {alone}\n",
        "CausalDiagnosis/utils/script.py": f"# /// script\n# dependencies = [\"{nowhere}==1.0\"]\n# ///\nimport {nowhere}\nimport {kept}\n",
        "CausalDiagnosis/results/runs/example/launcher.py": f"import {nowhere}\n",
    }
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8")
    found = undeclared(tmp_path)
    assert found == {_normalized(nowhere): ["CausalDiagnosis/utils/planted.py:9"],
                     training_only[0]: ["CausalDiagnosis/utils/training_package.py:1"],
                     **{d: ["CausalDiagnosis/utils/script.py:5"] for d in installed.get(kept, {_normalized(kept)})}}, found
