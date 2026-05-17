import json
import os
from argparse import ArgumentParser
import lmdb
from tqdm import tqdm

def convert_to_lmdb(json_paths: list[str], output_lmdb: str, base_dir: str = "", map_size: int = 1099511627776):
    """
    Convert datasets specified by JSON files into a single LMDB environment.
    map_size is set to 1TB by default (this is just the maximum virtual memory map size,
    it doesn't actually allocate this much disk space).
    """
    images = set()
    for json_path in json_paths:
        with open(json_path, "r", encoding="utf-8") as f:
            ds = json.load(f)
            images.update(ds["images"])

    images = list(images)

    os.makedirs(output_lmdb, exist_ok=True)

    env = lmdb.open(output_lmdb, map_size=map_size, subdir=True)

    with env.begin(write=True) as txn:
        for i, img in enumerate(tqdm(images, desc="Converting to LMDB")):
            img_path = os.path.join(base_dir, img)
            if not os.path.exists(img_path):
                print(f"Warning: file {img_path} not found. Skipping.")
                continue

            with open(img_path, "rb") as f:
                h5_bytes = f.read()

            # Use the relative image path as the key
            txn.put(img.encode("utf-8"), h5_bytes)

    env.close()
    print(f"Conversion complete! LMDB saved to {output_lmdb}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--json", type=str, nargs="+", required=True, help="Paths to input JSON dataset files (can be multiple)")
    parser.add_argument("--out_lmdb", type=str, required=True, help="Output LMDB directory path")
    parser.add_argument("--base_dir", type=str, default="", help="Base directory for original H5 image paths")
    parser.add_argument("--map_size", type=int, default=1099511627776, help="LMDB map size (default 1TB)")
    args = parser.parse_args()

    convert_to_lmdb(args.json, args.out_lmdb, args.base_dir, args.map_size)
