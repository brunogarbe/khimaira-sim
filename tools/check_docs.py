"""Build the documentation, execute tutorials, and check local HTML links.

Run with an environment containing the project's docs dependency group.
"""

import os
import shutil
import stat
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def remove_generated_tree(path):
    """Remove one validated build directory, including read-only cache files."""

    def make_writable_and_retry(function, target, _error):
        os.chmod(target, stat.S_IWRITE)
        function(target)

    shutil.rmtree(path, onexc=make_writable_and_retry)


def check_local_links(output):
    from bs4 import BeautifulSoup

    ids = {}
    pages = sorted(output.rglob("*.html"))
    parsed = {}
    for page in pages:
        soup = BeautifulSoup(page.read_text(encoding="utf-8"), "html.parser")
        parsed[page.resolve()] = soup
        ids[page.resolve()] = {tag["id"] for tag in soup.find_all(id=True)} | {
            tag["name"] for tag in soup.find_all("a", attrs={"name": True})
        }
    errors = []
    for page, soup in parsed.items():
        for tag in soup.find_all("a", href=True):
            link = urlsplit(tag["href"])
            if link.scheme or link.netloc:
                continue
            target = (page.parent / unquote(link.path)).resolve() if link.path else page
            if target.is_dir():
                target /= "index.html"
            if not target.is_file():
                errors.append(
                    f"{page.relative_to(output.resolve())}: missing {tag['href']}"
                )
            elif (
                link.fragment
                and target in ids
                and unquote(link.fragment) not in ids[target]
            ):
                errors.append(
                    f"{page.relative_to(output.resolve())}: missing anchor {tag['href']}"
                )
    if errors:
        raise RuntimeError(
            "Broken local documentation links:\n" + "\n".join(sorted(set(errors)))
        )
    print(
        f"Local links and anchors checked across {len(pages)} HTML pages.", flush=True
    )


def main():
    output = ROOT / "docs" / "_build"
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        MPLBACKEND="Agg",
        PYVISTA_OFF_SCREEN="true",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    for builder in ("html", "doctest"):
        # Clean only the named generated output, never the docs source or
        # another _build child (which may contain a user's environment).
        destination = output / builder
        resolved = destination.resolve()
        if resolved.parent != output.resolve() or resolved.name != builder:
            raise RuntimeError(f"Refusing to clean unexpected output: {resolved}")
        if destination.exists():
            remove_generated_tree(destination)
        command = [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            builder,
            "-E",
            "-a",
            "-W",
            "--keep-going",
        ]
        if builder == "doctest":
            command += ["-D", "plot_gallery=0"]
        command += [str(ROOT / "docs"), str(output / builder)]
        print(f"Building {builder}; log: {output / (builder + '.log')}", flush=True)
        with (output / (builder + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode:
            print((output / (builder + ".log")).read_text(encoding="utf-8"), flush=True)
            return result.returncode
    check_local_links(output / "html")
    print(
        "Documentation validation passed: HTML, API/examples, gallery, tutorials, local links."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
