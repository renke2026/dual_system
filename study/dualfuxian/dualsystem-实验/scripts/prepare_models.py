"""Prepare the exact small local models used by this project, once."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
MODELS = {
    'sentence-transformers/all-MiniLM-L6-v2': '1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
    'cross-encoder/ms-marco-TinyBERT-L-2-v2': '81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc',
}


def main():
    from huggingface_hub import snapshot_download
    from runtime_support import cached_model_path
    results = {}
    for repo, revision in MODELS.items():
        path = cached_model_path(repo)
        if path == repo:
            for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
                os.environ.pop(name, None)
            path = snapshot_download(repo_id=repo, revision=revision, endpoint='https://huggingface.co',
                allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt',
                    'special_tokens_map.json', 'pytorch_model.bin', 'modules.json',
                    'sentence_bert_config.json', 'config_sentence_transformers.json', '1_Pooling/*'])
            # The chosen revision is deliberately fixed for future installations.
            base = Path(path).parent.parent
            (base / 'refs').mkdir(exist_ok=True)
            (base / 'refs/main').write_text(revision, encoding='utf-8')
        results[repo] = {'path': path, 'revision': Path(path).name}
        print(repo + ': ready', flush=True)
    out = ROOT / '.cache/model_manifest.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
