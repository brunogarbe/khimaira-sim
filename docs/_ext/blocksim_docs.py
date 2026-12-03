"""Generate source-derived API/catalog pages and enforce documentation coverage."""

import ast
import importlib
import inspect
import json
import os
from pathlib import Path

from sphinx.errors import ExtensionError
from sphinx.util import logging

LOGGER = logging.getLogger(__name__)


def write_if_changed(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")


def public_targets():
    import blocksim

    targets = {}
    for module, names in blocksim._SUBMODULE_EXPORTS.items():
        for name in names:
            obj = getattr(blocksim, name)
            owner = getattr(obj, "__module__", "")
            # Aliased classes such as SimulatorResult get one defining target.
            if inspect.isclass(obj) or inspect.isfunction(obj):
                target = owner + "." + obj.__name__
            else:
                target = "blocksim." + module + "." + name
            targets[name] = target
    for name in blocksim.__all__:
        if name not in targets:
            obj = getattr(blocksim, name)
            owner = getattr(obj, "__module__", "blocksim._logging")
            targets[name] = owner + "." + name
    return targets


def read_manifest(root):
    manifest = json.loads(
        (root / "examples" / "manifest.json").read_text(encoding="utf-8")
    )
    entries = manifest["examples"]
    listed = [e["path"] for e in entries]
    actual = {p.relative_to(root).as_posix() for p in (root / "examples").rglob("*.py")}
    if len(set(listed)) != len(listed) or set(listed) != actual:
        raise ExtensionError(
            f"Example manifest mismatch: missing={sorted(actual - set(listed))}; "
            f"stale={sorted(set(listed) - actual)}; duplicates={len(listed) - len(set(listed))}"
        )
    for entry in entries:
        if not entry["title"] or not entry["subject"] or not entry["validation"]:
            raise ExtensionError(f"Incomplete example metadata: {entry['path']}")
    return entries


def prepare_sources(docs):
    root = docs.parent
    targets = public_targets()
    grouped = {}
    for target in sorted(set(targets.values())):
        module, name = target.rsplit(".", 1)
        grouped.setdefault(module, []).append(name)
    api_index = [
        "# API reference",
        "",
        "Reference entries are generated from the public exports at every build. "
        "The package-level names below link to their defining modules; aliases share one target.",
        "",
        "Start with {py:class}`blocksim.core.Block`, {py:class}`blocksim.core.System`, "
        "and {py:class}`blocksim.core.Simulator`.",
        "",
        "```{toctree}",
        ":maxdepth: 1",
        "",
    ]
    for module, names in grouped.items():
        api_index.append(module)
        body = [module, "=" * len(module), "", f".. automodule:: {module}", ""]
        mod = importlib.import_module(module)
        for name in names:
            obj = getattr(mod, name)
            full = module + "." + name
            if inspect.isclass(obj):
                body += [
                    f".. autoclass:: {full}",
                    "   :members:",
                    "   :undoc-members:",
                    "   :show-inheritance:",
                    "",
                ]
            elif inspect.isfunction(obj):
                body += [f".. autofunction:: {full}", ""]
            else:
                body += [f".. autodata:: {full}", "   :no-value:", ""]
        write_if_changed(
            docs / "_generated" / "api" / (module + ".rst"), "\n".join(body)
        )
    api_index += [
        "```",
        "",
        "## Public import names",
        "",
        "| Import from `blocksim` | Definition |",
        "|---|---|",
    ]
    api_index += [
        f"| `{name}` | {{py:obj}}`{target}` |"
        for name, target in sorted(targets.items())
    ]
    write_if_changed(
        docs / "_generated" / "api" / "index.md", "\n".join(api_index) + "\n"
    )

    entries = read_manifest(root)
    gallery_dir = docs / "_generated" / "gallery_sources"
    header = (
        "Executed examples\n=================\n\n"
        "These examples execute on every documentation build. Their numerical "
        "assertions must pass before the site can be published. The Python "
        "bodies come directly from the repository examples; only the gallery "
        "introduction is adapted.\n"
    )
    write_if_changed(gallery_dir / "GALLERY_HEADER.rst", header)
    expected_gallery = set()
    catalog = [
        "# Examples by subject",
        "",
        f"All {len(entries)} repository examples are indexed here. "
        "The **executed gallery** links show results checked during this build. "
        "Other pages provide source and installation instructions, without claiming a fresh run.",
        "",
        "Recorded runtimes are approximate Windows measurements from the September 2026 audit; "
        "they are guidance, not performance guarantees.",
        "",
        "```{toctree}",
        ":maxdepth: 1",
        "",
        "../gallery/index",
        "```",
        "",
    ]
    for subject in sorted({e["subject"] for e in entries}):
        catalog += [
            f"## {subject.replace('_', ' ').title()}",
            "",
            "```{toctree}",
            ":maxdepth: 1",
            "",
        ]
        for entry in [e for e in entries if e["subject"] == subject]:
            source = root / entry["path"]
            slug = source.parent.name + "__" + source.stem
            catalog.append(slug)
            page = docs / "_generated" / "examples" / (slug + ".md")
            rel = os.path.relpath(source, page.parent).replace(os.sep, "/")
            extras = ",".join(entry["extras"])
            install = (
                f'pip install "blocksim[{extras}]"' if extras else "pip install blocksim"
            )
            intro = [
                f"# {entry['title']}",
                "",
                f"**Subject:** {subject}. **Approximate runtime:** {entry['runtime_seconds']} s. "
                f"**Checks:** {entry['validation']}.",
                "",
                "```bash",
                install,
                f"python {entry['path']}",
                "```",
                "",
                "Run the command from a source checkout. "
                "The download below is the standalone repository script.",
                "",
                f"{{download}}`Download Python source <{rel}>`",
                "",
            ]
            if entry.get("gallery"):
                intro += [
                    f"[View the executed example and figures](../gallery/{slug}.rst).",
                    "",
                ]
                raw = source.read_text(encoding="utf-8-sig")
                tree = ast.parse(raw)
                doc = tree.body[0]
                if not (
                    isinstance(doc, ast.Expr)
                    and isinstance(doc.value, ast.Constant)
                    and isinstance(doc.value.value, str)
                ):
                    raise ExtensionError(f"Expected module introduction in {source}")
                title = entry["title"]
                replacement = (
                    '"""\n'
                    + title
                    + "\n"
                    + "=" * len(title)
                    + "\n\n"
                    + entry["summary"]
                    + "\n\n"
                    + "Validation: "
                    + entry["validation"]
                    + ".\n"
                    + '"""\n'
                )
                lines = raw.splitlines(keepends=True)
                lines[doc.lineno - 1 : doc.end_lineno] = [replacement]
                mirrored = gallery_dir / (slug + ".py")
                expected_gallery.add(mirrored)
                write_if_changed(mirrored, "".join(lines))
            else:
                intro += [
                    "This script is indexed but is **not executed by the documentation build**. "
                    "Run it locally with its dependencies to reproduce the results.",
                    "",
                ]
            intro += [
                "```{literalinclude} " + rel,
                ":language: python",
                ":linenos:",
                "```",
                "",
            ]
            write_if_changed(page, "\n".join(intro))
        catalog += ["```", ""]
    # Only remove obsolete generated mirror files, never original examples.
    for obsolete in gallery_dir.glob("*.py"):
        if obsolete not in expected_gallery:
            obsolete.unlink()
    write_if_changed(docs / "_generated" / "examples" / "index.md", "\n".join(catalog))
    write_if_changed(
        docs / "_generated" / "public-api.json", json.dumps(targets, indent=2) + "\n"
    )


def validate_coverage(app, env):
    targets = public_targets()
    objects = env.domains["py"].objects
    missing = {
        name: target for name, target in targets.items() if target not in objects
    }
    if missing:
        raise ExtensionError(f"Public API missing from documentation: {missing}")
    import blocksim

    if set(targets) != set(blocksim.__all__):
        raise ExtensionError("Public export mapping does not match blocksim.__all__")
    entries = read_manifest(Path(app.srcdir).parent)
    absent = [
        e["path"]
        for e in entries
        if "_generated/examples/"
        + Path(e["path"]).parent.name
        + "__"
        + Path(e["path"]).stem
        not in env.found_docs
    ]
    if absent:
        raise ExtensionError(f"Examples missing from documentation: {absent}")
    LOGGER.info(
        "Documentation coverage: %d public exports; %d examples.",
        len(targets),
        len(entries),
    )


def resolve_public_alias(app, env, node, contnode):
    target = node.get("reftarget", "")
    aliases = public_targets()
    name = target.removeprefix("blocksim.")
    canonical = aliases.get(name)
    if canonical:
        return env.domains["py"].resolve_xref(
            env, node["refdoc"], app.builder, "obj", canonical, node, contnode
        )
    return None


def setup(app):
    app.connect("env-updated", validate_coverage)
    app.connect("missing-reference", resolve_public_alias)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}


def gallery_argv(gallery_conf, script_vars):
    """Supply normal script context to examples that save beside __file__."""
    script_vars["example_globals"]["__file__"] = script_vars["src_file"]
    return []
