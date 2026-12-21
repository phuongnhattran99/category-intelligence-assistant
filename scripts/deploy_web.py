"""Upload web/ to the site bucket behind CloudFront (week5-plan §6, D1).

    uv run python scripts/deploy_web.py --bucket "$(terraform -chdir=infra output -raw web_bucket)"
    uv run python scripts/deploy_web.py --bucket ... --dry-run

Every file is sent with its content type and `Cache-Control: no-cache`: the
CachingOptimized policy honours it, so CloudFront asks S3 again after a second
and a new page shows at once, without an invalidation. The site is three small
files plus two fonts (about 90 KB, with their SIL Open Font License texts), so
the extra requests cost nothing on the flat-rate plan.

Only the files listed in FILES are uploaded, so nothing else in web/ (an
editor's swap file, a local test page) can reach the public site. Nothing is
deleted from the bucket.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "fonts/InterVariable-latin.woff2": "font/woff2",
    "fonts/JetBrainsMono-latin.woff2": "font/woff2",
    "fonts/OFL-Inter.txt": "text/plain; charset=utf-8",
    "fonts/OFL-JetBrainsMono.txt": "text/plain; charset=utf-8",
}
REGION = "us-west-2"


def uploads(web: Path = WEB) -> list[tuple[Path, str, str]]:
    missing = [name for name in FILES if not (web / name).is_file()]
    if missing:
        raise SystemExit(f"STOP: missing in {web}: {', '.join(missing)}")
    return [(web / name, name, kind) for name, kind in FILES.items()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    files = uploads()
    if args.dry_run:
        for path, key, kind in files:
            print(f"would upload {key} ({kind}, {path.stat().st_size} bytes)")
        return 0
    import boto3

    s3 = boto3.client("s3", region_name=args.region)
    for path, key, kind in files:
        s3.put_object(
            Bucket=args.bucket,
            Key=key,
            Body=path.read_bytes(),
            ContentType=kind,
            CacheControl="no-cache",
        )
        print(f"uploaded {key}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
