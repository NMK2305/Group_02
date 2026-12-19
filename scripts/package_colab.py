"""Build the complete submission with verified data for offline training."""

from scripts.package_submission import build


if __name__ == "__main__":
    print(build(offline=True))
