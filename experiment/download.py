"""Fetch GeoLife from Microsoft only when explicitly requested."""

import argparse
from pathlib import Path
import tempfile
import shutil
import zipfile
import urllib.request

URL = (
    "https://download.microsoft.com/download/f/4/8/"
    "f4894aa5-fdbc-481e-9285-d5f8c4c4f039/Geolife%20Trajectories%201.3.zip"
)
ROOT = Path(__file__).resolve().parents[1] / "private"
NAME = "Geolife Trajectories 1.3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--accept-terms",
        action="store_true",
        required=True,
        help="Confirm that you have reviewed and accept the Microsoft dataset terms",
    )
    parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if (ROOT / NAME).exists():
        raise FileExistsError(
            "Use the existing dataset or specify --root when preparing inputs."
        )
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp) / "data.zip"
        with urllib.request.urlopen(URL, timeout=120) as stream, path.open(
            "wb"
        ) as target:
            shutil.copyfileobj(stream, target)
        with zipfile.ZipFile(path) as archive:
            if sum(z.file_size for z in archive.infolist()) > 5_000_000_000:
                raise ValueError("Unexpected archive size")
            for z in archive.infolist():
                if (
                    not (Path(temp) / z.filename)
                    .resolve()
                    .is_relative_to(Path(temp).resolve())
                ):
                    raise ValueError("Invalid archive path")
            archive.extractall(temp)
        source = Path(temp) / NAME
        if len(list((source / "Data").glob("*/Trajectory/*.plt"))) != 18670:
            raise ValueError("Expected the 18,670-file GeoLife 1.3 release")
        source.rename(ROOT / NAME)


if __name__ == "__main__":
    main()
