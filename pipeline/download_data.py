import shutil
import zipfile
import urllib.request
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

import constants

CHUNK_SIZE = 1 << 20


def download_url(url, destination):
    with urllib.request.urlopen(url) as response, open(destination, "wb") as output:
        while chunk := response.read(CHUNK_SIZE):
            output.write(chunk)


def download_statements():
    directory = constants.RAW_DIR / "mental_health"
    archive = directory / "download.zip"

    if (directory / constants.RAW_CSV_NAME).exists():
        return

    directory.mkdir(parents=True, exist_ok=True)
    download_url(constants.KAGGLE_URL, archive)

    with zipfile.ZipFile(archive) as contents:
        contents.extract(constants.RAW_CSV_NAME, directory)

    archive.unlink()


def download_news():
    directory = constants.RAW_DIR / "ag_news"
    hf_hub_download(
        repo_type="dataset",
        local_dir=directory,
        repo_id=constants.OOD_REPO,
        filename=constants.OOD_FILE,
    )
    shutil.rmtree(directory / ".cache", ignore_errors=True)


def download_model():
    files = list_repo_files(constants.MODEL_NAME)
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    snapshot_download(
        constants.MODEL_NAME,
        local_dir=constants.PRETRAINED_DIR,
        allow_patterns=["*.json", "*.txt", weights],
    )
    shutil.rmtree(constants.PRETRAINED_DIR / ".cache", ignore_errors=True)


def main():
    constants.ensure_dirs()

    print("Downloading the mental-health statements")
    download_statements()

    print("Downloading AG News")
    download_news()

    print(f"Downloading {constants.MODEL_NAME}")
    download_model()


if __name__ == "__main__":
    main()
