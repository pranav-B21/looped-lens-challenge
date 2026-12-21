"""Write the credits for the training photos: one row per photo, with its original Flickr link."""
import json
from zipfile import ZipFile

from vg_data import STORE

flickr = {}
with ZipFile(STORE / "annotations_trainval2017.zip") as z:
    for split in ("train", "val"):
        for im in json.loads(z.read(f"annotations/instances_{split}2017.json"))["images"]:
            flickr[im["id"]] = (im["flickr_url"], im["license"])
rows = [r for r in json.loads((STORE / "rows.json").read_text()) if r["split"] == "train"]
rows += [r for r in json.loads((STORE / "wide.json").read_text()) if r["split"] == "train" and "coco" in r]
assert len(rows) == 3900 and all(flickr[r["coco"]][1] == 4 for r in rows)
lines = ["visual_genome_id\tcoco_id\tflickr_url\tlicence"]
lines += [f"{r['image']}\t{r['coco']}\t{flickr[r['coco']][0]}\tCC BY 2.0" for r in rows]
(STORE.parent / "patch-reader-v2-sources.tsv").write_text("\n".join(lines) + "\n")
print(len(rows), lines[1])
