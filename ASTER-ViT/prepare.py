import argparse
import io
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent / "inputs"
NAME = "vit"
MODEL = "timm/vit_base_patch16_224.orig_in21k_ft_in1k"
IMAGENET = "datasets/ILSVRC/imagenet-1k/data"
SEED = 42
DEV_DUPLICATES = (10771, 13766, 23970, 26245, 31326, 34189, 40445, 44380, 46830)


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
    for file in ("config.json", "model.safetensors"):
        download(f"{MODEL}/{file}", folder / file)
    return folder


def image_number(path):
    match = re.search(r"ILSVRC2012_val_(\d+)", path or "")
    if not match:
        raise ValueError(f"Expected an ImageNet validation filename, got {path!r}")
    return int(match[1])


def image_batches():
    hub = HfFileSystem()
    shards = sorted(hub.glob(f"{IMAGENET}/validation-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No validation shards in {IMAGENET}")
    for shard in shards:
        with TemporaryFile() as stream:
            hub.get_file(shard, outfile=stream)
            with pq.ParquetFile(stream) as parquet:
                for batch in parquet.iter_batches(batch_size=128, columns=["image", "label"]):
                    image = batch.column("image")
                    numbers = [image_number(s) for s in image.field("path").to_pylist()]
                    yield pa.record_batch([pa.array(numbers), batch.column("label"), image.field("bytes")],
                                          names=["number", "label", "jpeg"])


def imagenet(root):
    path = root / "imagenet" / "validation.arrow"
    if not path.is_file():
        batches = image_batches()
        first = next(batches)
        with write_file(path) as out, pa.ipc.new_file(out, first.schema) as writer:
            writer.write_batch(first)
            for batch in batches:
                writer.write_batch(batch)
    return pa.ipc.open_file(pa.memory_map(str(path), "r")).read_all()


def split_indices(numbers, labels, role):
    def split(ids, fraction):
        return train_test_split(ids, test_size=fraction, stratify=labels[ids], random_state=SEED)

    train, rest = split(np.argsort(numbers), .2)
    dev, test = split(rest, .5)
    dev = dev[~np.isin(numbers[dev], DEV_DUPLICATES)]
    return {"train": train, "dev": dev, "test": test}[role]


class ImageNet(Dataset):
    def __init__(self, root, role, config, limit=None):
        data = imagenet(root)
        self.images = data["jpeg"]
        self.labels = data["label"].to_numpy()
        self.indices = split_indices(data["number"].to_numpy(), self.labels, role)[:limit]
        self.mean = torch.tensor(config["mean"])[:, None, None]
        self.std = torch.tensor(config["std"])[:, None, None]
        self.crop = config["input_size"][-1]
        self.resize = int(self.crop / config["crop_pct"])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        with Image.open(io.BytesIO(self.images[i].as_py())) as image:
            image = image.convert("RGB")
        w, h = image.size
        size = tuple(int(self.resize * side / min(w, h)) for side in (w, h))
        image = image.resize(size, Image.Resampling.BICUBIC)
        x, y = (round((side - self.crop) / 2) for side in size)
        image = image.crop((x, y, x + self.crop, y + self.crop))
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous().float()
        return rgb.div_(255).sub_(self.mean).div_(self.std), int(self.labels[i])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download the timm backbone and prepare ImageNet-1K validation images for ASTER."
    )
    parser.add_argument("--assets", type=Path, default=ROOT, help="Hugging Face download directory")
    root = parser.parse_args().assets
    weights(root)
    imagenet(root)
