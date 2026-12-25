"""Run a single 32K decode attention benchmark and refresh the dashboard."""

import argparse
import subprocess
import sys

if __package__:
    from . import _bootstrap  # noqa: F401
else:
    import _bootstrap  # noqa: F401

from benchmarks.attention.config import REPO, SITE
from benchmarks.attention.dashboard.publish import publish, publish_screen


def run(module, *args):
    """Give each benchmark a fresh CUDA context."""
    subprocess.run(
        [sys.executable, "-B", "-u", "-m", f"benchmarks.attention.{module}", *args],
        cwd=REPO,
        check=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--papers",
        action="store_true",
        help="Run the one-query paper accuracy controls separately.",
    )
    parser.add_argument(
        "--full", action="store_true", help="Run model quality and decode timing."
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Run the reference sweep and layout replay.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a saved --full quality run."
    )
    options = parser.parse_args(argv)
    if options.papers:
        if options.full or options.diagnostics or options.resume:
            parser.error("--papers runs separately")
        run("diagnostics.paper_controls")
        return
    if options.resume and not options.full:
        parser.error("--resume requires --full")

    if options.diagnostics:
        run("screen", "--diagnostics")
        run("diagnostics.layout")
    elif not options.full:
        run("screen")
        publish_screen()

    if options.full:
        flags = [f for f in ("--resume", "--diagnostics") if getattr(options, f[2:])]
        run("model.quality", *flags)
        for length in ("32768", "16384"):
            run("model.timing", "--length", length)
    if options.full or options.diagnostics:
        publish()
    if (SITE / "index.html").is_file():
        print(SITE / "index.html")


if __name__ == "__main__":
    main()
