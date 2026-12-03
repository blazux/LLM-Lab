"""Prepare a bounded English/French web corpus from pinned public datasets.

Downloads selected documents by streaming. No model is created or trained.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

SOURCES = {
    'en': dict(name='HuggingFaceFW/fineweb-edu', subset='sample-10BT',
               revision='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', validation_split='train'),
    'fr': dict(name='HuggingFaceFW/fineweb-2', subset='fra_Latn',
               revision='af9c13333eb981300149d5ca60a8e9d659b276b9', validation_split='test'),
}


def select_documents(rows, count, seen, min_chars=200, max_chars=12000):
    """Select whole documents, removing normalized duplicates across all splits."""
    selected = []
    scanned = 0
    for row in rows:
        scanned += 1
        text = row.get('text')
        if isinstance(text, str):
            text = text.strip()
            digest = hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()
            if text and min_chars <= len(text) <= max_chars and digest not in seen:
                seen.add(digest)
                selected.append({'text': text})
                if len(selected) == count:
                    return selected, scanned
        if scanned >= max(10000, count * 100):
            break
    raise ValueError(f'Only {len(selected)} eligible distinct documents found; requested {count}')


def write_documents(path, rows):
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_rows(name, subset, *, split, revision, streaming=True):
    """Read only text batches with synchronous Parquet I/O."""
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq
    if name == SOURCES['en']['name'] and subset == SOURCES['en']['subset'] and split == 'train':
        directory = 'sample/10BT'
    elif name == SOURCES['fr']['name'] and subset == SOURCES['fr']['subset'] and split in {'train', 'test'}:
        directory = f'data/fra_Latn/{split}'
    else:
        raise ValueError('Unknown corpus source or split')
    fs = HfFileSystem()
    for entry in HfApi().list_repo_tree(name, repo_type='dataset', path_in_repo=directory, revision=revision):
        if not entry.path.endswith('.parquet'):
            continue
        with fs.open(f'datasets/{name}@{revision}/{entry.path}', 'rb', block_size=1 << 20) as handle:
            with pq.ParquetFile(handle, pre_buffer=False) as parquet:
                for batch in parquet.iter_batches(batch_size=256, columns=['text'], use_threads=False):
                    yield from ({'text': text} for text in batch.column('text').to_pylist())


def prepare(output, train_documents=5000, validation_documents=128, min_chars=200, max_chars=12000, loader=None):
    if train_documents < 1 or validation_documents < 1 or not 0 <= min_chars <= max_chars:
        raise ValueError('Document counts must be positive and character bounds valid')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if loader is None:
        loader = parquet_rows
    with ExitStack() as streams:
        def stream(language, split):
            source = SOURCES[language]
            rows = iter(loader(source['name'], source['subset'], split=split,
                               revision=source['revision'], streaming=True))
            if hasattr(rows, 'close'):
                streams.callback(rows.close)
            return rows
        en = stream('en', 'train')
        seen = set()
        selected = {'train': {}, 'validation': {}}
        metadata = {}
        # Reserve validation before reading training. English continues after its
        # validation prefix; French uses the dataset's native test split.
        for language, rows in [('en', en), ('fr', stream('fr', 'test'))]:
            values, scanned = select_documents(rows, validation_documents, seen, min_chars, max_chars)
            selected['validation'][language] = values
            metadata[language] = {'source': SOURCES[language], 'validation': {'documents': len(values), 'source_rows_read': scanned}}
            print(f'{language}: selected {len(values)} validation documents', flush=True)
        for language, rows in [('en', en), ('fr', stream('fr', 'train'))]:
            values, scanned = select_documents(rows, train_documents, seen, min_chars, max_chars)
            selected['train'][language] = values
            metadata[language]['train'] = {'documents': len(values), 'source_rows_read': scanned}
            print(f'{language}: selected {len(values)} training documents', flush=True)
    files = {}
    for split in ['train', 'validation']:
        for language in ['en', 'fr']:
            name = f'{split}-{language}.jsonl'
            files[name] = write_documents(output / name, selected[split][language])
        # Equal document counts and deterministic alternation, not equal token counts.
        merged = [row for pair in zip(selected[split]['en'], selected[split]['fr']) for row in pair]
        name = f'{split}.jsonl'
        files[name] = write_documents(output / name, merged)
    manifest = dict(version=1, sources=metadata, min_chars=min_chars, max_chars=max_chars,
        selection='First eligible whole documents in stream order; English validation prefix excluded from training; French native test used for validation. Global normalized exact deduplication. Alternating languages by document, not by token.',
        license='ODC-By-1.0 database terms; underlying web-content rights remain applicable. Consult each dataset card.',
        sha256=files)
    (output / 'corpus.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--train-documents', type=int, default=5000, help='Documents per language')
    p.add_argument('--validation-documents', type=int, default=128, help='Documents per language')
    p.add_argument('--min-chars', type=int, default=200)
    p.add_argument('--max-chars', type=int, default=12000)
    args = p.parse_args()
    result = prepare(args.output_dir, args.train_documents, args.validation_documents, args.min_chars, args.max_chars)
    print(json.dumps({'output': str(args.output_dir), 'files': result['sha256']}))


if __name__ == '__main__':
    main()
