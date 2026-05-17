import json
import os
from argparse import ArgumentParser

import webdataset as wds


def convert_to_wds(json_path: str, output_pattern: str, base_dir: str = "", maxcount: int = 1000):
    """
    Convert a dataset specified by a JSON file (containing "images", "labels", etc.)
    into WebDataset .tar archives.
    
    output_pattern: e.g., "data/train-%06d.tar"
    """
    with open(json_path, "r", encoding="utf-8") as f:
        ds = json.load(f)
    
    images = ds["images"]
    labels = ds["labels"]
    labels_family = ds.get("labels_family", [None]*len(images))
    labels_genus = ds.get("labels_genus", [None]*len(images))
    
    os.makedirs(os.path.dirname(output_pattern) or ".", exist_ok=True)
    
    sink = wds.ShardWriter(output_pattern, maxcount=maxcount)
    for i, (img, lbl, fam, gen) in enumerate(zip(images, labels, labels_family, labels_genus)):
        img_path = os.path.join(base_dir, img)
        if not os.path.exists(img_path):
            print(f"Warning: file {img_path} not found. Skipping.")
            continue
            
        with open(img_path, "rb") as f:
            h5_bytes = f.read()
            
        sample = {
            "__key__": f"{i:08d}",
            "h5": h5_bytes,
            "cls": str(lbl).encode("utf-8"),
        }
        if fam is not None:
            sample["fam"] = str(fam).encode("utf-8")
        if gen is not None:
            sample["gen"] = str(gen).encode("utf-8")
            
        sink.write(sample)
        
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1}/{len(images)} samples")
            
    sink.close()
    print("Conversion complete!")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--json", type=str, required=True, help="Path to input JSON dataset file")
    parser.add_argument("--out", type=str, required=True, help="Output pattern, e.g. 'data/train-%06d.tar'")
    parser.add_argument("--base_dir", type=str, default="", help="Base directory for image paths")
    parser.add_argument("--maxcount", type=int, default=1000, help="Max items per tar file")
    args = parser.parse_args()
    
    convert_to_wds(args.json, args.out, args.base_dir, args.maxcount)
