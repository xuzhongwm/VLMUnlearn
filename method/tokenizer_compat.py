"""Lossless BPE merge serialization downgrade: pair arrays -> 'left right'."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def prepare():
    source=ROOT/'assets/model/tokenizer.json'
    target=ROOT/'data/tokenizer_compat.json'
    target.parent.mkdir(exist_ok=True)
    manifest_path=ROOT/'data/tokenizer_compat_manifest.json'
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    if target.exists() and manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old['source_sha256']==source_hash and old['target_sha256']==hashlib.sha256(target.read_bytes()).hexdigest():
            return target
    doc=json.loads(source.read_text(encoding='utf-8'))
    model=doc['model']
    assert model['type']=='BPE' and not model.get('ignore_merges',False)
    merges=model['merges']
    if merges and isinstance(merges[0],list):
        assert all(len(pair)==2 and all(' ' not in token for token in pair) for pair in merges)
        model['merges']=[' '.join(pair) for pair in merges]
    temp=target.with_name(target.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(doc,ensure_ascii=False),encoding='utf-8')
    temp.replace(target)
    manifest=dict(source_sha256=source_hash,
                  target_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                  change='Only BPE merge pair serialization; no vocab/normalizer/special token changes')
    temp=manifest_path.with_name(manifest_path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(manifest,indent=2))
    temp.replace(manifest_path)
    return target

if __name__=='__main__':
    print(prepare())
