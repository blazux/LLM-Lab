"""Document-scoped language examples and training-only tokenizer construction."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random

import torch

from .tokenizer import BOS_ID, EOS_ID, PAD_ID, encode, fit_tokenizer, token_pieces, tokenizer_inspection
from .corpus import CorpusError, analyze_documents, prepare_documents, source_manifest

DATA = Path(__file__).parent / 'data'


class LanguageDataError(ValueError):
    code = 'dataset_error'


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LanguageDataError(f'{name} must be an integer >= {minimum}.')
    return value


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value >= 1:
        raise LanguageDataError(f'{name} must be a finite fraction in [0, 1).')
    return float(value)


def _documents(task, seed):
    dataset = task.get('dataset')
    if not isinstance(dataset, str) or dataset not in {'names', 'sentences', 'custom_text'}:
        raise LanguageDataError('Choose names, sentences or custom_text.')
    if dataset == 'custom_text':
        rows = task.get('documents')
        if not isinstance(rows, list) or not rows:
            raise LanguageDataError('Add at least one text document.')
        source = 'Personal text documents supplied to this local project.'
    else:
        rows = [dict(text=line, source=f'LLM-Lab/{dataset}', license='MIT',
                     language=('fr' if ' trouve ' in line else 'en') if dataset == 'sentences' else 'und')
                for line in (DATA / f'language-{dataset}.txt').read_text(encoding='utf-8').splitlines() if line]
        source = 'LLM-Lab synthetic fictional names, MIT.' if dataset == 'names' else 'LLM-Lab synthetic English/French sentence patterns, MIT.'
        additions = task.get('documents', [])
        if not isinstance(additions, list):
            raise LanguageDataError('Additional documents must be a list of text documents.')
        rows.extend(additions)
        if additions:
            source += ' Includes additional personal documents supplied to this local project.'
    train_fraction = _fraction(task.get('train_fraction'), 'train_fraction')
    validation_fraction = _fraction(task.get('validation_fraction'), 'validation_fraction')
    if train_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise LanguageDataError('Use a positive training fraction and leave some documents for test.')
    documents, unassigned = [], []
    for index, row in enumerate(rows):
        if isinstance(row, str):
            row = dict(text=row)
        if not isinstance(row, dict) or not isinstance(row.get('text'), str) or not row['text']:
            raise LanguageDataError('Every document needs nonempty text.')
        split = row.get('split')
        if split not in {None, 'train', 'validation', 'test'}:
            raise LanguageDataError('A document split must be train, validation or test.')
        metadata = {}
        for key, default in [('source', 'personal'), ('language', 'und'), ('license', 'unspecified')]:
            value = row.get(key, default)
            if not isinstance(value, str) or not value:
                raise LanguageDataError(f'Document {key} must be a nonempty string.')
            metadata[key] = value
        weight = row.get('weight', 1)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise LanguageDataError('Document weight must be a finite positive number.')
        documents.append(dict(id=index, text=row['text'], split=split, weight=weight, **metadata))
    analysis = analyze_documents(documents)
    try:
        documents, report = prepare_documents(documents, task.get('corpus', {}))
    except CorpusError as error:
        raise LanguageDataError(str(error)) from error
    unassigned = [index for index, row in enumerate(documents) if row['split'] is None]
    random.Random(seed).shuffle(unassigned)
    count_train = max(1, int(len(unassigned) * train_fraction)) if unassigned else 0
    count_validation = int(len(unassigned) * validation_fraction)
    for offset, index in enumerate(unassigned):
        documents[index]['split'] = 'train' if offset < count_train else 'validation' if offset < count_train + count_validation else 'test'
    if not any(row['split'] == 'train' for row in documents):
        raise LanguageDataError('Assign at least one training document.')
    report['after_preparation'] = analyze_documents(documents)
    return documents, source, analysis, report


def prepare_language_data(task: dict, seed: int) -> dict:
    _integer(seed, 'seed')
    context = _integer(task.get('context_length'), 'context_length', 1)
    documents, source, analysis, report = _documents(task, seed)
    example_mode = task.get('example_mode', 'prefix')
    if example_mode not in {'prefix', 'blocks'}:
        raise LanguageDataError('example_mode must be prefix or blocks.')
    config = task.get('tokenizer')
    if not isinstance(config, dict):
        raise LanguageDataError('Choose tokenizer settings before preparing the data.')
    tokenizer = fit_tokenizer([row['text'] for row in documents if row['split'] == 'train'], config)
    inputs, targets, example_documents = [], [], []
    split_examples = {name: [] for name in ('train', 'validation', 'test')}
    document_preview = []
    examples = []
    for document in documents:
        ids = encode(document['text'], tokenizer, add_bos=True, add_eos=True)
        document_preview.append(dict(**document,
                                     ids=ids, pieces=token_pieces(ids, tokenizer)))
        positions = range(1, len(ids)) if example_mode == 'prefix' else range(0, len(ids)-1, context)
        for position in positions:
            if example_mode == 'prefix':
                start = max(0, position - context)
                preceding = ids[start:position]
                padding = context - len(preceding)
                row = [PAD_ID] * padding + preceding
                shifted = [-100] * padding + ids[start+1:position+1]
                last_target = ids[position]
            else:
                preceding = ids[position:position+context]
                following = ids[position+1:position+context+1]
                padding = context-len(following)
                # Blocks never cross a document or split boundary. Only real
                # next-token pairs are retained, including the final EOS target.
                row = preceding[:len(following)] + [PAD_ID]*padding
                shifted = following + [-100]*padding
                last_target = following[-1]
            index = len(inputs)
            inputs.append(row)
            targets.append(shifted)
            example_documents.append(document['id'])
            split_examples[document['split']].append(index)
            # Keep complete context examples inspectable; this is a small local corpus.
            examples.append(dict(index=index, document_id=document['id'], split=document['split'],
                inputs=row, input_ids=row, target_ids=shifted, targets=shifted,
                pieces=token_pieces(row, tokenizer), target_pieces=[tokenizer['vocab'][id] if id >= 0 else '—' for id in shifted],
                loss_mask=[id != -100 for id in shifted], last_target=last_target, position=position))
    protocol = 'document-prefix-left-pad-next-token-v1' if example_mode == 'prefix' else 'document-nonoverlap-right-pad-next-token-v1'
    # Keep the original lot-B identity for unchanged requests/checkpoints.
    # Provenance has its own fingerprint; sampling/preparation settings enter
    # the dataset identity only when explicitly selected.
    identity = dict(schema_version=1,
                    documents=[{key: row[key] for key in ('id', 'text', 'split')} for row in documents],
                    tokenizer=tokenizer, context_length=context, protocol=protocol)
    if task.get('corpus'):
        identity['corpus'] = task['corpus']
    if any(row['weight'] != 1 for row in documents):
        identity['document_weights'] = {str(row['id']): row['weight'] for row in documents}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    counts = {name: len(indexes) for name, indexes in split_examples.items()}
    doc_counts = {name: sum(row['split'] == name for row in documents) for name in split_examples}
    manifest = source_manifest(documents)
    source_fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    document_by_id = {row['id']: row for row in documents}
    example_sources = [document_by_id[document_id]['source'] for document_id in example_documents]
    weights = task.get('corpus', {}).get('source_weights')
    train_sources = sorted({row['source'] for row in documents if row['split'] == 'train'})
    if weights is not None and set(weights) != set(train_sources):
        raise LanguageDataError('source_weights must specify exactly the retained training sources: ' + ', '.join(train_sources))
    sampling_weights = None
    if weights is not None or any(row['weight'] != 1 for row in documents if row['split'] == 'train'):
        raw = [float(document_by_id[example_documents[index]]['weight']) for index in split_examples['train']]
        if weights is not None:
            maxima = {source: max(weight for weight, index in zip(raw, split_examples['train']) if example_sources[index] == source) for source in train_sources}
            relative = [weight/maxima[example_sources[index]] for weight, index in zip(raw, split_examples['train'])]
            totals = {source: math.fsum(weight for weight, index in zip(relative, split_examples['train']) if example_sources[index] == source) for source in train_sources}
            source_scale = max(weights.values())
            raw = [weight / totals[example_sources[index]] * (weights[example_sources[index]]/source_scale) for weight, index in zip(relative, split_examples['train'])]
        else:
            maximum = max(raw)
            raw = [weight/maximum for weight in raw]
        if any(not math.isfinite(weight) or weight <= 0 for weight in raw):
            raise LanguageDataError('The selected weights exceed the representable float64 probability range; use a smaller ratio between weights.')
        sampling_weights = torch.tensor(raw, dtype=torch.float64)
    from collections import Counter
    observed = dict(Counter(example_sources[index] for index in split_examples['train']))
    mass = {source: sum((float(sampling_weights[offset]) if sampling_weights is not None else 1) for offset, index in enumerate(split_examples['train']) if example_sources[index] == source) for source in train_sources}
    total_mass = sum(mass.values())
    mixture = dict(enabled=sampling_weights is not None, desired_weights=weights,
                   desired_probabilities={source: value/total_mass for source, value in mass.items()},
                   observed_train_examples=observed,
                   observed_train_documents=dict(Counter(row['source'] for row in documents if row['split'] == 'train')),
                   sampling='Deterministic weighted sampling with replacement of training examples only.' if sampling_weights is not None else 'Deterministic permutation without replacement of training examples.',
                   weight_definition='source_weights sets source probability mass; document weight changes relative example probabilities within a source. Without source_weights, document weights multiply example probabilities.')
    lengths = [len(row['ids']) for row in document_preview]
    token_statistics = dict(document_tokens_including_boundaries=sum(lengths),
                            minimum_document_tokens=min(lengths), maximum_document_tokens=max(lengths),
                            mean_document_tokens=sum(lengths)/len(lengths),
                            active_sequence_targets={name: sum(sum(target != -100 for target in targets[index]) for index in indexes) for name, indexes in split_examples.items()},
                            last_target_count=counts)
    preview = dict(dataset=task['dataset'], source=source, context_length=context, vocab_size=tokenizer['vocab_size'],
                   vocabulary=tokenizer['vocab'], tokenizer=tokenizer_inspection(tokenizer, documents[0]['text']),
                   tokenizer_state=tokenizer, tokenizer_fit_split='train',
                   splits=counts, document_counts=doc_counts, example_counts=counts, fingerprint=fingerprint,
                   documents=document_preview, examples=examples,
                   corpus_analysis=analysis, preparation_report=report, source_manifest=manifest,
                   source_fingerprint=source_fingerprint, mixture=mixture, example_mode=example_mode,
                   token_statistics=token_statistics,
                   loss_definition=('Nonoverlapping document blocks predict each next token once, including EOS. Right padding has target -100 and contributes no loss.' if example_mode == 'blocks' else 'Each real context position predicts the next token; left padding has target -100 and contributes no loss. The fixed-context MLP predicts only the last target.'),
                   protocol=protocol)
    return dict(tokenizer=tokenizer, inputs=torch.tensor(inputs, dtype=torch.long), targets=torch.tensor(targets, dtype=torch.long),
                indices={name: torch.tensor(indexes, dtype=torch.long) for name, indexes in split_examples.items()},
                fingerprint=fingerprint, preview=preview, example_documents=torch.tensor(example_documents, dtype=torch.long),
                example_sources=example_sources, sampling_weights=sampling_weights, source_fingerprint=source_fingerprint,
                vocab_size=tokenizer['vocab_size'], pad_id=PAD_ID)


def preview_language_dataset(task: dict, seed: int) -> dict:
    return prepare_language_data(task, seed)['preview']
