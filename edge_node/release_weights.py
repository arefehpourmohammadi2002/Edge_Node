"""Provide a temporary local checkpoint from a GitHub release."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


RELEASE_API = "https://api.github.com/repos/arefehpourmohammadi2002/Edge_Node/releases"


class ReleaseDownloadError(RuntimeError):
    pass


class ReleaseWeights:
    def __init__(self, tag, token=None):
        self.tag = tag
        self.token = token
        self.assets = None

    def _open(self, url, accept, *, authenticated=False):
        request = Request(url, headers={"Accept": accept, "User-Agent": "edge-worker"})
        if authenticated and self.token:
            request.add_unredirected_header("Authorization", f"Bearer {self.token}")
        return urlopen(request, timeout=60)

    @contextmanager
    def checkpoint(self, filename):
        try:
            if self.assets is None:
                url = f"{RELEASE_API}/tags/{quote(self.tag, safe='')}"
                with self._open(url, "application/vnd.github+json", authenticated=True) as response:
                    release = json.load(response)
                self.assets = {
                    asset["name"]: asset for asset in release["assets"]
                    if asset["state"] == "uploaded"
                }
            asset = self.assets.get(filename)
            if asset is None:
                raise ReleaseDownloadError(f"{filename} is missing from release {self.tag}")
        except (OSError, URLError, ValueError, KeyError) as exc:
            raise ReleaseDownloadError(f"Cannot read release {self.tag}: {exc}") from exc

        with TemporaryDirectory(prefix="edge-checkpoint-") as directory:
            path = Path(directory) / filename
            digest = hashlib.sha256()
            size = 0
            try:
                url = (
                    f"{RELEASE_API}/assets/{asset['id']}" if self.token
                    else asset["browser_download_url"]
                )
                with self._open(
                    url, "application/octet-stream", authenticated=bool(self.token)
                ) as response, path.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        size += len(chunk)
                        if size > asset["size"]:
                            raise ReleaseDownloadError(f"Download exceeds expected size: {filename}")
                        output.write(chunk)
                        digest.update(chunk)
                expected_digest = asset.get("digest")
                if size != asset["size"] or (
                    expected_digest and expected_digest != f"sha256:{digest.hexdigest()}"
                ):
                    raise ReleaseDownloadError(f"Download verification failed: {filename}")
            except (OSError, URLError, KeyError) as exc:
                raise ReleaseDownloadError(f"Cannot download {filename}: {exc}") from exc
            yield path
