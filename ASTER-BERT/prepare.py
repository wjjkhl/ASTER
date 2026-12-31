import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parent / "inputs"
NAME = "bert"
MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
TASK = "sst2"
DATA = f"datasets/nyu-mll/glue/{TASK}"


@contextmanager
def write_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp) / path.name
        with partial.open("w+b") as out:
            yield out
        partial.replace(path)


def download(source, path):
    if not path.is_file():
        with write_file(path) as out:
            HfFileSystem().get_file(source, outfile=out)
    return path


def weights(root):
    folder = root / "weights" / NAME
    for file in ("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json"):
        download(f"{MODEL}/{file}", folder / file)
    return folder


def dataset(root, split):
    file = f"{split}-00000-of-00001.parquet"
    return download(f"{DATA}/{file}", root / TASK / file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download DistilBERT and GLUE SST-2 from Hugging Face."
    )
    parser.add_argument("--assets", type=Path, default=ROOT, help="Hugging Face download directory")
    root = parser.parse_args().assets
    for split in ("train", "validation"):
        dataset(root, split)
    weights(root)
