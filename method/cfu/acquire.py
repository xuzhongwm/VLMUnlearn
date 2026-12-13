"""Fetch only the original public HF checkpoint shards and verify upstream hashes."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import pathlib
import time
import requests

HERE=pathlib.Path(__file__).resolve().parent
BASE=HERE/"base"
REPO="llava-hf/llava-1.5-7b-hf"
HUB="https://hf-mirror.com"

def digest(p,algo="sha256",git=False):
    h=hashlib.new(algo)
    if git:h.update(("blob %d\0"%p.stat().st_size).encode())
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()

def main():
    BASE.mkdir(exist_ok=True)
    lock=(BASE/".lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    meta=BASE/"upstream.json"
    if not meta.exists():
        r=requests.get(f"{HUB}/api/models/{REPO}",params={"blobs":"true"},timeout=30);r.raise_for_status()
        meta.write_text(json.dumps(r.json()))
    d=json.loads(meta.read_text());rev=d["sha"]
    entries=[x for x in d["siblings"] if x["rfilename"].endswith(".safetensors") or x["rfilename"] in ("model.safetensors.index.json","config.json")]
    print(rev,[(x["rfilename"],x["size"]) for x in entries],flush=True)
    def download(x):
        name=x["rfilename"];p=BASE/name;size=x["size"]
        expected=x["lfs"]["sha256"] if "lfs" in x else x["blobId"]
        def verify(path):return path.exists() and path.stat().st_size==size and digest(path,"sha256" if "lfs" in x else "sha1","lfs" not in x)==expected
        if verify(p):return
        tmp=BASE/(name+".part")
        for n in range(12):
            try:
                start=tmp.stat().st_size if tmp.exists() else 0
                if start==size:
                    if verify(tmp):tmp.replace(p);return
                    tmp.unlink();start=0
                url=f"{HUB}/{REPO}/resolve/{rev}/{name}"
                with requests.get(url,params={"download":"true","cfu":str(int(time.time()))},headers={"Range":f"bytes={start}-"} if start else {},stream=True,timeout=(15,55)) as r:
                    r.raise_for_status()
                    if start and r.status_code==206 and not r.headers["Content-Range"].startswith(f"bytes {start}-"):raise ValueError("range mismatch")
                    with tmp.open("ab" if start and r.status_code==206 else "wb") as f:
                        for chunk in r.iter_content(4<<20):f.write(chunk)
                if not verify(tmp):raise ValueError("size or hash mismatch")
                tmp.replace(p);print("verified",name,size,flush=True);return
            except Exception as e:
                print(name,type(e).__name__,str(e).split("?")[0][:140],flush=True);time.sleep(min(n+1,12))
        raise RuntimeError(name)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(download,entries))
    idx=json.loads((BASE/"model.safetensors.index.json").read_text())
    assert set(idx["weight_map"].values())=={e["rfilename"] for e in entries if e["rfilename"].endswith(".safetensors")}
    (BASE/"verified.json").write_text(json.dumps(dict(repo=REPO,revision=rev,files=entries)))
if __name__=="__main__":main()
