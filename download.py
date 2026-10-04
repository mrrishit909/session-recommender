"""Step 1: the Retailrocket e-commerce events (views, add-to-carts, transactions), from a login-free Zenodo copy.

    ~/tools/venv/bin/python download.py   -> data/view.tsv addtocart.tsv transaction.tsv item_category.tsv, results/pull.json

Data: Retailrocket "Retailrocket recommender system dataset" (a real shop's visitor events, 2015-05-03 to 2015-09-18, collected over 4.5 months). The publisher's home is Kaggle
(https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), which needs a login to download, so it is NOT used. This script reads the copy on Zenodo
(https://zenodo.org/records/10998222, uploader MTandHJ), which has the same events split into three files by event type, and needs no login. LICENCE, stated honestly: the
Zenodo record says CC BY 4.0, but the Kaggle page of the original publisher says CC BY-NC-SA 4.0. The stricter one (non-commercial, share-alike) is treated as binding: this repo is
non-commercial, never commits the raw data (data/ is gitignored) and publishes only aggregate results. Cite: Retailrocket, Retailrocket recommender system dataset (2016), Kaggle, CC BY-NC-SA 4.0.
Only the three small event members of the Zenodo zips (and the category rows of the item-properties member) are read, by HTTP range requests; the 900 MB item-properties file is streamed, filtered to
its `categoryid` rows and not kept. Visitor and item ids are the publisher's anonymised numbers. Nothing else is committed: results/pull.json holds the sizes and sha256 of what was read.
"""
import hashlib
import io
import json
import ssl
import time
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import certifi

HERE = Path(__file__).parent
CTX = ssl.create_default_context(cafile=certifi.where())
BASE = "https://zenodo.org/api/records/10998222/files/{}.zip/content"
EVENTS = {"view.tsv": "RetailrocketView", "addtocart.tsv": "RetailrocketAddtocart", "transaction.tsv": "RetailrocketTransaction"}


class RangeFile(io.RawIOBase):
    """A seekable file over HTTP range requests, so zipfile can open single members without fetching the whole zip."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(self._get(0, 0, True).headers["Content-Range"].split("/")[1])

    def _get(self, a, b, head=False):
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                r = urllib.request.urlopen(req, context=CTX, timeout=120)
                return r if head else r.read()
            except OSError:
                if attempt == 4: raise
                time.sleep(3 * (attempt + 1))

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size: return 0
        data = self._get(self.pos, min(self.pos + len(buf), self.size) - 1)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(name):
    return zipfile.ZipFile(io.BufferedReader(RangeFile(BASE.format(name)), buffer_size=1 << 20))


def main():
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "licence_note": "Zenodo record: CC BY 4.0; original publisher (Kaggle page): CC BY-NC-SA 4.0; the stricter is treated as binding", "files": {}}
    for out, zname in EVENTS.items():
        z = open_zip(zname)
        member = [i for i in z.infolist() if i.filename.endswith(".inter")][0]
        raw = z.open(member).read()
        (HERE / "data" / out).write_bytes(raw)
        info["files"][out] = {"url": BASE.format(zname), "member": member.filename, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    z = open_zip("RetailrocketTransaction")
    member = [i for i in z.infolist() if i.filename.endswith(".item")][0]
    n = 0
    with z.open(member) as fh, open(HERE / "data" / "item_category.tsv", "wb") as out:
        for line in fh:                                       # ITEM_TIMESTAMP, ITEM, PROPERTY, VALUE (tab separated)
            if b"\tcategoryid\t" in line:
                out.write(line); n += 1
    raw = (HERE / "data" / "item_category.tsv").read_bytes()
    info["files"]["item_category.tsv"] = {"url": BASE.format("RetailrocketTransaction"), "member": member.filename + " (categoryid rows only)", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "rows": n}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({k: v["bytes"] for k, v in info["files"].items()}))


if __name__ == "__main__":
    main()
