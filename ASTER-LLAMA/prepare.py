import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parent / "inputs"
NAME = "llama"
MODEL = "meta-llama/Llama-3.1-8B"
TASK = "boolq"
DATA = f"datasets/google/{TASK}@35b264d03638db9f4ce671b711558bf7ff0f80d5/data"


@contextmanager
def write_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        partial = Path(temp) / path.name
        with partial.open("w+b") as out:
            yield out
        partial.replace(path)


def asset(folder, name, source):
    if Path(name).name != name:
        raise ValueError(f"Invalid asset filename {name!r}")
    path = folder / name
    if not path.is_file():
        if source is None:
            raise FileNotFoundError(path)
        with write_file(path) as out:
            HfFileSystem().get_file(f"{source}/{name}", outfile=out)
    return path


def weights(root, model_dir):
    folder = model_dir or root / "weights" / NAME
    source = MODEL if model_dir is None else None
    files = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    if source:
        files.add("special_tokens_map.json")
    index = "model.safetensors.index.json"
    if (folder / index).is_file() or not (folder / "model.safetensors").is_file():
        manifest = asset(folder, index, source)
        shards = json.loads(manifest.read_text())["weight_map"]
        if not shards:
            raise ValueError(f"Empty weight index in {folder}")
        files.update(shards.values())
    for name in sorted(files):
        asset(folder, name, source)
    return folder


def dataset(root, split):
    return asset(root / TASK, f"{split}-00000-of-00001.parquet", DATA)


def add_inputs(parser):
    parser.add_argument("--assets", type=Path, default=ROOT, help="Download directory (default: inputs/)")
    parser.add_argument("--model-dir", type=Path, help="Use local Hugging Face Llama 3.1-8B weights")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Prepare BoolQ and Llama 3.1-8B. Downloads require model access.")
    add_inputs(cli)
    args = cli.parse_args()
    for split in ("train", "validation"):
        dataset(args.assets, split)
    weights(args.assets, args.model_dir)
