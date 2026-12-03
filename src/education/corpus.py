"""Explicit, document-preserving corpus analysis and preparation.

No language detector or external dataset is invoked: language and license are
declared provenance, with unknown values kept visible.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
import unicodedata


class CorpusError(ValueError):
    code = 'dataset_error'


def normalized_text(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _groups(documents, normalize=False):
    grouped = defaultdict(list)
    for row in documents:
        value = normalized_text(row['text']) if normalize else row['text']
        grouped[value].append(row)
    return [dict(document_ids=[row['id'] for row in rows],
                 splits=sorted({row['split'] for row in rows if row.get('split') is not None}),
                 cross_split=len({row['split'] for row in rows if row.get('split') is not None}) > 1,
                 text_sha256=hashlib.sha256(text.encode()).hexdigest())
            for text, rows in grouped.items() if len(rows) > 1]


def analyze_documents(documents):
    lengths = [len(row['text']) for row in documents]
    edges = [0, 16, 32, 64, 128, 256, 512, 1024]
    histogram = [dict(minimum=low, maximum=edges[index+1]-1 if index+1 < len(edges) else None,
                      count=sum(low <= length and (index+1 == len(edges) or length < edges[index+1]) for length in lengths))
                 for index, low in enumerate(edges)]
    exact, normalized = _groups(documents), _groups(documents, True)
    return dict(document_count=len(documents), characters=sum(lengths),
                lengths=dict(minimum=min(lengths) if lengths else None, maximum=max(lengths) if lengths else None,
                             mean=sum(lengths)/len(lengths) if lengths else None),
                length_histogram=histogram,
                sources=dict(Counter(row['source'] for row in documents)),
                languages=dict(Counter(row['language'] for row in documents)),
                licenses=dict(Counter(row['license'] for row in documents)),
                metadata_basis='Declared document metadata; unknown values are not inferred.',
                exact_duplicates=exact, normalized_duplicates=normalized,
                cross_split_duplicates=dict(exact=[row for row in exact if row['cross_split']],
                                            normalized=[row for row in normalized if row['cross_split']]))


def prepare_documents(documents, config):
    if not isinstance(config, dict):
        raise CorpusError('corpus must be an object.')
    allowed = {'deduplicate', 'deduplication', 'min_characters', 'max_characters', 'languages', 'source_weights'}
    unknown = set(config)-allowed
    if unknown:
        raise CorpusError(f'Unknown corpus settings: {", ".join(sorted(unknown))}.')
    if 'deduplicate' in config and not isinstance(config['deduplicate'], bool):
        raise CorpusError('deduplicate must be a boolean.')
    mode = config.get('deduplication', 'exact')
    if mode not in {'exact', 'normalized'}:
        raise CorpusError('deduplication must be exact or normalized.')
    for key in ('min_characters', 'max_characters'):
        if key in config and (isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < (1 if key == 'max_characters' else 0)):
            raise CorpusError(f'{key} must be a nonnegative integer (maximum at least one).')
    if config.get('max_characters', float('inf')) < config.get('min_characters', 0):
        raise CorpusError('max_characters must be at least min_characters.')
    languages = config.get('languages')
    if languages is not None and (not isinstance(languages, list) or not languages or any(not isinstance(value, str) or not value for value in languages)):
        raise CorpusError('languages must be a nonempty list of declared language codes.')
    weights = config.get('source_weights')
    if weights is not None and (not isinstance(weights, dict) or not weights or any(not isinstance(key, str) or not key or isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for key, value in weights.items())):
        raise CorpusError('source_weights must map each training source to a finite positive weight.')
    kept, removed, seen = [], [], {}
    for row in documents:
        reason = None
        if len(row['text']) < config.get('min_characters', 0):
            reason = 'below_min_characters'
        elif len(row['text']) > config.get('max_characters', float('inf')):
            reason = 'above_max_characters'
        elif languages is not None and row['language'] not in languages:
            reason = 'language_not_selected'
        key = normalized_text(row['text']) if mode == 'normalized' else row['text']
        if reason is None and config.get('deduplicate', False) and key in seen:
            reason = 'duplicate'
        if reason:
            removed.append(dict(document_id=row['id'], reason=reason,
                                duplicate_of=seen.get(key) if reason == 'duplicate' else None))
        else:
            kept.append(dict(row))
            seen[key] = row['id']
    return kept, dict(configuration=dict(config), input_count=len(documents), retained_count=len(kept),
                      removed=removed, order='Explicit filters and deduplication before assignment of unassigned documents to splits.',
                      deduplication_retention='First retained document in input order; explicit splits are preserved.')


def source_manifest(documents):
    """Useful provenance without copying raw documents into checkpoints/exports."""
    return [dict(document_id=row['id'], split=row['split'], source=row['source'],
                 language=row['language'], license=row['license'], weight=row['weight'],
                 characters=len(row['text']), text_sha256=hashlib.sha256(row['text'].encode()).hexdigest())
            for row in documents]
