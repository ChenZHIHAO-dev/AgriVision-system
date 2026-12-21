"""Build the cleaned manifest of one crop from its configuration.

Usage (repository root)::

    python scripts/build_clean_manifest.py --crop maize --version vYYYYMMDD-NN
    python scripts/build_clean_manifest.py --crop wheat --report-only

The crop configuration (``configs/datasets/clean-manifest/<crop>.json``) names the source table,
the author-label mapping, the review rule of every source and the usage-rights rule. The build
reads its inputs only; it never opens an archive, computes an image fingerprint or edits the
catalog. Every run first reports how many rows each admission line (research,
production_candidate) could train and how they cover the classes; ``--report-only`` stops there
and writes nothing. A formal build writes the data 3.0 layout under ``<root>/data`` and never
admits training. ``--allow-invalid`` builds a diagnostic copy under ``docs/local`` instead:
nothing in it is trainable and nothing under ``data`` is touched.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.clean_manifest import rights  # noqa: E402
from scripts.clean_manifest.builder import run  # noqa: E402
from scripts.clean_manifest.shared import BuildError  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crop", help="crop id; selects configs/datasets/clean-manifest/<crop>.json")
    parser.add_argument("--config", help="crop configuration; default: the one of --crop")
    parser.add_argument("--root", default=ROOT, help="repository holding the inputs and receiving data/")
    parser.add_argument("--out-root", help="diagnostic builds only: the root whose docs/local receives the copy")
    parser.add_argument("--version", help="dataset version, vYYYYMMDD-NN; a build that writes needs one")
    parser.add_argument("--purpose", choices=tuple(rights.PURPOSE_SCOPES), default=rights.DEFAULT_PURPOSE,
                        help="admission line the build declares; it decides which rows get usage train")
    parser.add_argument("--rights-rule", help=f"default: the rule of the configuration; {rights.LEGACY_RULE} reads "
                        f"the rule of the earlier versions of a crop and is for diagnostic comparisons only")
    parser.add_argument("--report-only", action="store_true",
                        help="report the trainable rows and their class coverage, write nothing and stop")
    parser.add_argument("--allow-invalid", action="store_true",
                        help="diagnostic build: record invalid findings instead of stopping, write only under "
                             "docs/local and mark every row as not trainable")
    parser.add_argument("--force", action="store_true",
                        help="compatibility option; existing formal or derived outputs are never overwritten")
    for key in ("labels", "catalog", "source-table", "proposal", "parent-manifest", "sealed-test", "sealed-test-root"):
        parser.add_argument(f"--{key}", help="override the path the crop configuration names")
    for key in ("fingerprints", "evaluation", "legacy-validation"):
        parser.add_argument(f"--{key}", action="append",
                            help="repeatable; given values replace the list of the crop configuration")
    parser.add_argument("--review", action="append", default=[], metavar="NAME=PATH",
                        help="override the record file of one review of the configuration")
    parser.add_argument("--review-index", action="append", default=[], metavar="NAME=PATH",
                        help="override the member index file of one review keyed by archive member")
    options = parser.parse_args(argv)
    if not options.config and not options.crop:
        raise BuildError("Name the crop with --crop, or its configuration with --config")
    options.config = options.config or f"configs/datasets/clean-manifest/{options.crop}.json"
    for key in ("review", "review_index"):
        setattr(options, key, dict(item.split("=", 1) for item in getattr(options, key)))
    if not options.report_only and not options.version:
        raise BuildError("A build that writes needs --version vYYYYMMDD-NN")
    return run(options)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BuildError as error:
        print(f"build_clean_manifest: {error}", file=sys.stderr)
        sys.exit(2)
