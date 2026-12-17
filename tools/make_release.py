"""Build the public copy of this repository, with its history, minus what must not be published.

The working repository contains figures with thumbnails of primary-dataset (Kaggle) images, whose
licence is not stated, and private working documents (drafts, notes, planning). Pushing it as it is
would publish them, including in old commits. This script:

  1. clones the repository (all commits and the prereg-v1.0 tag) into a new folder;
  2. rewrites every commit so that it keeps only the files allowed by KEEP below (git filter-branch);
     commits left empty are dropped; commit dates, messages and the tag are kept;
  3. purges the removed files' data from the clone;
  4. adds one commit with the public README, PROVENANCE.md (what was removed, and a map from the
     original commit ids to the new ones) and FIGURES.md (paper figure numbers -> files);
  5. checks the result: no disallowed path in any commit, no removed image reachable, the training
     code identical to the prereg-v1.0 tag, and no private strings in the final files.

  python -I tools/make_release.py                    # -> ../rice-leaf-augmentation
  python -I tools/make_release.py --force            # rebuild a folder this script made before
  python -I tools/make_release.py --with-manuscript  # also add paper/draft/manuscript*.md (at publication)

Nothing is pushed. The working repository is not changed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "RELEASE_BUILT_BY_MAKE_RELEASE"
REPO_URL = "https://github.com/CodeToAI-Studio/rice-leaf-augmentation"
PREREG_FILES = ["src/train.py", "src/models.py", "src/metrics.py", "src/data", "src/run_plan.py"]
PRIVATE_LIST = ROOT / ".release_private_strings"  # gitignored: strings that must never be published, one per line
NOTE_STRINGS = [":\\Users\\", ":/Users/", "/c/Users/"]  # local paths in logs: reported, not fatal

# Paths kept in every commit. Everything else is removed from the whole history.
KEEP = [
    r"^(src|tests|configs|experiments|data/splits|results)/",
    r"^tools/(?!restore_lid_after_runs\.sh$)",
    r"^figures/results/(?!fig8_gradcam\.(png|svg)$)",  # fig8_gradcam.* shows Kaggle images
    r"^figures/(augmentation|audit)/(?!.*kaggle)",     # sheets with Kaggle thumbnails
    r"^data/raw/DOWNLOADS\.md$", r"^data/\.gitkeep$", r"^models/\.gitkeep$",
    r"^logs/(research_journal\.md|deviations\.md|data_audit_[^/]*\.md|duplicate_report\.md"
    r"|biology_check_[^/]*\.md|pilot_[^/]*\.md|pilot_run\.log|main_runs\.log|extension_runs\.log"
    r"|extension_failures\.csv|dup_extension_runs\.log|dup_extension_failures\.csv|make_results_[^/]*\.log)$",
    r"^references/(research_project\.bib|search_log_[^/]*\.md)$",
    r"^(README\.md|LICENSE|LICENSE-DATA\.md|CITATION\.cff|requirements\.txt|\.gitignore)$",
]
KEEP_RE = [re.compile(p) for p in KEEP]
FINAL_ONLY = {"PROVENANCE.md", "FIGURES.md"}
MANUSCRIPT = ["paper/draft/manuscript.md", "paper/draft/manuscript_filled.md"]

REMOVED_SUMMARY = """\
- Figures showing thumbnails of primary-dataset (Kaggle) images, whose licence is not stated:
  `figures/results/fig8_gradcam.*` and the sheets in `figures/audit/` and `figures/augmentation/`
  with `kaggle` in their names. The paper uses only CC BY images (Figure 1, Supplementary Figure S4).
  `tools/make_results.py` still makes `fig8_gradcam.*` locally from your own download.
- Private working documents: manuscript drafts and author notes (`paper/`), reading notes and
  literature planning (`references/` except the BibTeX file and the search log), early planning notes
  (`ROADMAP.md`, `DAY1_DONE.md`, `day1_research_understanding.md`, `top5_papers_lit_review/`),
  learning notebooks (`notebooks/`), reference-manager and local-file logs, laptop power settings, and
  a laptop helper script (`tools/restore_lid_after_runs.sh`).
- No code, configuration, split file, run result, analysis output or research log used to produce
  the results was removed.
"""


def private_strings() -> list[str]:
    if not PRIVATE_LIST.exists():
        sys.exit(f"create {PRIVATE_LIST.name} (gitignored) with the strings that must never be published, one per line")
    return [l.strip() for l in PRIVATE_LIST.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def keep(path: str) -> bool:
    return any(r.search(path) for r in KEEP_RE)


def git(*args, cwd, check=True, capture=True, env=None):
    r = subprocess.run(["git", *args], cwd=cwd, check=False, text=True, encoding="utf-8",
                       capture_output=capture, env=env)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed in {cwd}:\n{r.stderr}")
    return r.stdout if capture else ""


def index_filter() -> int:
    """Run by git filter-branch inside each commit: drop every indexed path that KEEP does not allow."""
    out = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True).stdout
    drop = [p for p in out.decode("utf-8").split("\0") if p and not keep(p)]
    if drop:
        subprocess.run(["git", "update-index", "--force-remove", "-z", "--stdin"],
                       input="\0".join(drop).encode("utf-8"), check=True)
    return 0


def rmtree(path: Path):
    def onerror(func, p, _):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onerror=onerror)


def commit_map(src: Path, out: Path):
    """Original commit -> public commit, matched on author time and subject (both kept by the rewrite)."""
    fmt = "%H%x09%at%x09%s"
    new = {}
    for line in git("log", "--all", f"--format={fmt}", cwd=out).splitlines():
        h, t, s = line.split("\t", 2)
        new[(t, s)] = h
    rows = []
    for line in git("log", "--all", "--reverse", f"--format={fmt}", cwd=src).splitlines():
        h, t, s = line.split("\t", 2)
        date = dt.datetime.fromtimestamp(int(t), dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        rows.append((h[:7], new.get((t, s), "")[:7], date, s))
    return rows


def public_readme(text: str, prereg_new: str, with_manuscript: bool) -> str:
    def sub(old, new):
        nonlocal text
        if text.count(old) != 1:
            sys.exit(f"README: expected exactly one occurrence of: {old[:70]}")
        text = text.replace(old, new)

    sub("(commit `08a89ac`)", f"(commit `{prereg_new}` in this public history; see [PROVENANCE.md](PROVENANCE.md))")
    sub("logs/            research journal, data audit, pilot, power settings, run log",
        "logs/            research journal, data audit, pilot, deviations, run logs")
    sub("paper/           manuscript draft\n",
        "paper/           manuscript, with its numbers filled from results/analysis/\n" if with_manuscript else "")
    sub("references/      BibTeX and reading notes (PDFs are not in git)",
        "references/      BibTeX and the literature search log")
    sub("tools/           results pipeline; a helper that restores the laptop lid setting after the runs",
        "tools/           results pipeline, exploratory analyses, manuscript filler, this release builder")
    sub("figures/         audit, augmentation examples, results",
        "figures/         audit, augmentation examples, results (paper numbering: FIGURES.md)")
    sub(" and the scripts in `paper/`)", ")")
    head, sep, _ = text.partition("\n## Before a public release\n")
    if not sep:
        sys.exit("README: no 'Before a public release' section to remove")
    text = head.rstrip() + "\n\n## History of this repository\n\n" + (
        "This public repository keeps the full commit history of the working repository, including the "
        "`prereg-v1.0` tag, with some files removed from every commit (figures showing images of the "
        "unlicensed primary dataset, and private working notes). What was removed, and a map from the "
        "original commit ids to the ones here, are in [PROVENANCE.md](PROVENANCE.md).\n")
    return text


def provenance(rows, prereg_old, prereg_new, src_head) -> str:
    lines = [
        "# Provenance of this public repository", "",
        f"Built on {dt.date.today().isoformat()} by `tools/make_release.py` from the working repository "
        f"at commit `{src_head[:7]}`. The history was rewritten with `git filter-branch` so that every commit "
        "keeps only the allowed files; commit messages, author dates and the `prereg-v1.0` tag were kept, "
        "and commits left empty were dropped. Rewriting changes every commit id, so the ids mentioned in the "
        "research journal and logs are the original ones; the table below maps them.", "",
        "## What was removed from every commit", "", REMOVED_SUMMARY,
        "## Pre-registration", "",
        f"The protocol, hypotheses, analysis plan and code were tagged `prereg-v1.0` before the first run "
        f"(original commit `{prereg_old[:7]}`, here `{prereg_new[:7]}`). To check that the training code used "
        "for every run is the tagged code:", "",
        "```bash", f"git diff prereg-v1.0 -- {' '.join(PREREG_FILES)}   # prints nothing", "```", "",
        "Commit dates are recorded by the author's computer; they are not an independent timestamp.", "",
        "## Commit map", "",
        "| Original | Public | Date | Message |", "|---|---|---|---|",
    ]
    for old, new, date, subj in rows:
        lines.append(f"| `{old}` | {('`' + new + '`') if new else 'dropped (touched only removed files)'} | {date} | {subj.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


FIGURES = """\
# Figures in the paper and their files

The figure files keep the names the scripts give them; this table maps them to the paper's numbering.

| Paper | File |
|---|---|
| Figure 1 | `figures/augmentation/aug_examples_riceleafdiseasebd_paper.png` (images: Munna et al., RiceLeafDiseaseBD, CC BY 4.0) |
| Figure 2 | `figures/results/fig1_macro_f1_vs_fraction.{png,svg}` |
| Figure 3 | `figures/results/fig3_cost.{png,svg}` |
| Figure 4 | `figures/results/fig2_per_class_f1_change.{png,svg}` |
| Figure 5 | `figures/results/fig6_corruption.{png,svg}` |
| Figure 6 | `figures/results/fig7_external.{png,svg}` |
| Supplementary Figure S1 | `figures/audit/class_counts.png` |
| Supplementary Figure S2 | `figures/results/fig4_confusion.{png,svg}` |
| Supplementary Figure S3 | `figures/results/fig5_reliability.{png,svg}` |
| Supplementary Figure S4 | `figures/results/fig8_gradcam_riceleafdiseasebd.{png,svg}` (images: Munna et al., RiceLeafDiseaseBD, CC BY 4.0) |
| Supplementary Figure S5 | `figures/results/fig9_duplicate_dose.{png,svg}` (exploratory duplicate extension) |

`tools/make_results.py` also writes `figures/results/fig8_gradcam.*` (the same maps on primary-dataset
images) from your own download; it is not distributed because that dataset's licence is not stated.
"""


def check(src: Path, out: Path, extra_final: set[str]) -> list[str]:
    problems = []
    # 1. every path in every commit is allowed
    paths = set(git("log", "--all", "--name-only", "--format=", cwd=out).split())
    bad = sorted(p for p in paths if not keep(p) and p not in FINAL_ONLY | extra_final)
    if bad:
        problems.append(f"{len(bad)} disallowed paths in the public history, e.g. {bad[:5]}")
    # 2. no removed image is reachable (compare blob ids with every removed image in the original history)
    removed_blobs = set()
    for line in git("rev-list", "--objects", "--all", cwd=src).splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and not keep(parts[1]) and re.search(r"\.(png|jpe?g|svg|pdf|docx|pptx)$", parts[1], re.I):
            removed_blobs.add(parts[0])
    reachable = {line.split(" ", 1)[0] for line in git("rev-list", "--objects", "--all", cwd=out).splitlines()}
    leaked = removed_blobs & reachable
    if leaked:
        problems.append(f"{len(leaked)} removed images still reachable in the public history")
    # 3. training code identical to the tag
    if git("diff", "prereg-v1.0", "HEAD", "--", *PREREG_FILES, cwd=out).strip():
        problems.append("training code differs from the prereg-v1.0 tag")
    # 4. private strings (from the gitignored list, so the list itself is never published)
    for s in private_strings():
        hit = git("grep", "-l", "-i", "-F", s, "HEAD", cwd=out, check=False).strip()
        if hit:
            problems.append(f"private string {s!r} in: {hit.splitlines()[:5]}")
    return problems


def main(argv=None):
    if argv is None and sys.argv[1:2] == ["--index-filter"]:
        return index_filter()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT.parent / "rice-leaf-augmentation"))
    ap.add_argument("--force", action="store_true", help="replace a folder this script built before")
    ap.add_argument("--with-manuscript", action="store_true", help="add the manuscript (at publication)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("the public copy must be outside the working repository")
    if git("status", "--porcelain", "--untracked-files=no", cwd=ROOT).strip():
        sys.exit("commit or stash your changes first: the public copy is built from commits only")
    if out.exists():
        if not (a.force and (out / ".git" / MARKER).exists()):
            sys.exit(f"{out} exists; use --force only to rebuild a folder this script made")
        rmtree(out)

    src_head = git("rev-parse", "HEAD", cwd=ROOT).strip()
    prereg_old = git("rev-list", "-n", "1", "prereg-v1.0", cwd=ROOT).strip()
    author = git("log", "-1", "--format=%an%x09%ae", cwd=ROOT).strip().split("\t")

    print(f"cloning {ROOT} -> {out}")
    git("clone", "--quiet", "--no-local", "--no-hardlinks", str(ROOT), str(out), cwd=ROOT.parent)
    git("remote", "remove", "origin", cwd=out)
    (out / ".git" / MARKER).write_text(f"built from {src_head}\n", encoding="utf-8")

    print("rewriting history (keeping only allowed files in every commit)")
    env = dict(os.environ, FILTER_BRANCH_SQUELCH_WARNING="1")
    filt = f'"{Path(sys.executable).as_posix()}" -I "{Path(__file__).resolve().as_posix()}" --index-filter'
    r = subprocess.run(["git", "filter-branch", "--force", "--prune-empty", "--index-filter", filt,
                        "--tag-name-filter", "cat", "--", "--all"], cwd=out, env=env, text=True,
                       encoding="utf-8", capture_output=True)
    if r.returncode != 0:
        sys.exit(f"filter-branch failed:\n{r.stderr[-2000:]}")

    print("purging removed data")
    for ref in git("for-each-ref", "--format=%(refname)", "refs/original/", cwd=out).split():
        git("update-ref", "-d", ref, cwd=out)
    git("reflog", "expire", "--expire=now", "--all", cwd=out)
    git("gc", "--quiet", "--prune=now", "--aggressive", cwd=out)
    git("checkout", "--quiet", "--force", "HEAD", cwd=out)
    git("clean", "-fdxq", cwd=out)

    prereg_new = git("rev-list", "-n", "1", "prereg-v1.0", cwd=out).strip()
    rows = commit_map(ROOT, out)
    readme = public_readme((out / "README.md").read_text(encoding="utf-8"), prereg_new[:7], a.with_manuscript)
    (out / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    (out / "PROVENANCE.md").write_text(provenance(rows, prereg_old, prereg_new, src_head), encoding="utf-8", newline="\n")
    (out / "FIGURES.md").write_text(FIGURES, encoding="utf-8", newline="\n")
    extra = set()
    if a.with_manuscript:
        for m in MANUSCRIPT:
            (out / m).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / m, out / m)
            extra.add(m)
    git("add", "README.md", "PROVENANCE.md", "FIGURES.md", *sorted(extra), cwd=out)
    git("-c", f"user.name={author[0]}", "-c", f"user.email={author[1]}", "commit", "--quiet", "-m",
        "Prepare the public release\n\nPublic README, PROVENANCE.md (what was removed from the history, "
        "and the commit map) and FIGURES.md (paper figure numbers).", cwd=out)

    problems = check(ROOT, out, extra)
    n_commits = git("rev-list", "--count", "--all", cwd=out).strip()
    n_files = len(git("ls-files", cwd=out).splitlines())
    size = sum(f.stat().st_size for f in (out / ".git").rglob("*") if f.is_file()) / 1e6
    notes = {s: git("grep", "-l", "-F", s, "HEAD", cwd=out, check=False).count("\n") for s in NOTE_STRINGS}
    print(f"\npublic copy: {out}\n  {n_commits} commits, {n_files} files, .git {size:.0f} MB, "
          f"prereg-v1.0 = {prereg_new[:7]} (was {prereg_old[:7]})")
    print("  files mentioning local paths (not fatal): " + ", ".join(f"{k!r}: {v}" for k, v in notes.items()))
    if problems:
        print("\nCHECKS FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("  checks passed: only allowed files in every commit; no removed image reachable; "
          "training code identical to prereg-v1.0; no private strings")
    print(f"\nNothing was pushed. To publish, create {REPO_URL} (empty, no README) and push from {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
