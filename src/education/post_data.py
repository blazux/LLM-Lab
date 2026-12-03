"""Small offline post-training datasets and auditable assistant-only targets.

Conversations use the explicit text headers ``system:\n``, ``user:\n`` and
``assistant:\n``. Headers and non-assistant turns are context only. Each
assistant content token and its EOS is a supervised target. Tokenization is
performed segment by segment with the existing, frozen tokenizer vocabulary.
"""
from __future__ import annotations

import copy
import random
import re

from .engine import EducationError, _float, _hash
from .tokenizer import encode, token_pieces, PAD_ID, UNK_ID, BOS_ID, EOS_ID


POST_DATASETS = {'conversations', 'preferences', 'arithmetic'}
DATA_PROTOCOL = 'role_headers_segment_encoding_assistant_content_and_eos_v1'
OFFLINE_ARITHMETIC = [dict(prompt=f'{left}+{right}=', answer=str(left + right)) for left in range(4) for right in range(4)]
OFFLINE_CONVERSATIONS = [dict(messages=[dict(role='user', content=row['prompt']),
    dict(role='assistant', content=row['answer'])]) for row in OFFLINE_ARITHMETIC]
OFFLINE_PREFERENCES = [dict(prompt=row['prompt'], chosen=row['answer'], rejected=str(int(row['answer']) + 1)) for row in OFFLINE_ARITHMETIC]


def _text(value, label, empty=False):
    if not isinstance(value, str) or (not value and not empty):
        raise EducationError(f'{label} must be {"a" if empty else "nonempty"} text.', 'dataset_error')
    return value


def arithmetic_answer(prompt):
    match = re.fullmatch(r'\s*(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*', prompt)
    if not match:
        raise EducationError('Arithmetic prompts must be an integer expression such as 2+3=, 7-4= or 2*3=.', 'dataset_error')
    left, operation, right = int(match[1]), match[2], int(match[3])
    # A finite local verifier, never eval() or an external reward model.
    if max(abs(left), abs(right)) > 1_000_000:
        raise EducationError('Arithmetic operands must have absolute value at most 1000000.', 'dataset_error')
    return str(left + right if operation == '+' else left - right if operation == '-' else left * right)


def arithmetic_reward(response, expected):
    value = response.strip()
    return float(bool(re.fullmatch(r'[+-]?\d+', value)) and int(value) == int(expected))


def conversation_tokens(messages, tokenizer):
    if not isinstance(messages, list) or not messages:
        raise EducationError('A conversation needs a nonempty messages list.', 'dataset_error')
    ids, assistant = [BOS_ID], [False]
    for message in messages:
        if not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant'}:
            raise EducationError('Message roles must be system, user or assistant.', 'dataset_error')
        content = _text(message.get('content'), 'Message content')
        role = message['role']
        header = encode(role + ':\n', tokenizer)
        ids.extend(header); assistant.extend([False] * len(header))
        values = encode(content, tokenizer)
        ids.extend(values); assistant.extend([role == 'assistant'] * len(values))
        if role == 'assistant':
            ids.append(EOS_ID); assistant.append(True)
        newline = encode('\n', tokenizer)
        ids.extend(newline); assistant.extend([False] * len(newline))
    if not any(assistant):
        raise EducationError('A conversation needs at least one assistant response.', 'dataset_error')
    return ids, assistant


def response_tokens(prompt, response, tokenizer):
    prefix = [BOS_ID] + encode('user:\n', tokenizer) + encode(_text(prompt, 'Prompt'), tokenizer)
    prefix += encode('\n', tokenizer) + encode('assistant:\n', tokenizer)
    values = encode(_text(response, 'Response'), tokenizer) + [EOS_ID]
    return prefix, values


def fixed_context(prefix, context_length):
    values = prefix[-context_length:]
    return [PAD_ID] * (context_length - len(values)) + values


def supervised_examples(ids, assistant, context_length):
    return [dict(input_ids=fixed_context(ids[max(0, position-context_length):position], context_length), target=ids[position],
                 target_position=position, target_is_assistant=True,
                 input_assistant_mask=([False] * max(0, context_length - position) + assistant[max(0, position-context_length):position]))
            for position in range(1, len(ids)) if assistant[position]]


def _records(task):
    dataset = task.get('dataset')
    if dataset not in POST_DATASETS:
        raise EducationError('Choose conversations, preferences or arithmetic for post-training.', 'dataset_error')
    field, offline = {'conversations': ('conversations', OFFLINE_CONVERSATIONS),
                      'preferences': ('preferences', OFFLINE_PREFERENCES), 'arithmetic': ('arithmetic', OFFLINE_ARITHMETIC)}[dataset]
    provided = field in task
    rows = copy.deepcopy(task[field] if provided else offline)
    if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
        raise EducationError(f'{field} must be a nonempty list of records.', 'dataset_error')
    for row in rows:
        if row.get('split') not in {None, 'train', 'validation', 'test'}:
            raise EducationError('Each split must be train, validation or test.', 'dataset_error')
        if dataset == 'conversations':
            if not isinstance(row.get('messages'), list):
                raise EducationError('Conversation records need messages.', 'dataset_error')
        elif dataset == 'preferences':
            for name in ('prompt', 'chosen', 'rejected'):
                _text(row.get(name), name)
            if row['chosen'] == row['rejected']:
                raise EducationError('Chosen and rejected responses must differ.', 'dataset_error')
        else:
            expected = arithmetic_answer(_text(row.get('prompt'), 'Arithmetic prompt'))
            if 'answer' in row and str(row['answer']).strip() != expected:
                raise EducationError('The supplied answer disagrees with the arithmetic verifier.', 'dataset_error')
            row['answer'] = expected
    return rows, ('provided_local' if provided else 'synthetic_offline_v1')


def prepare_post_data(task, tokenizer, context_length, seed):
    records, source = _records(task)
    fraction = _float(task.get('train_fraction'), 'train_fraction', 0, 1)
    validation = _float(task.get('validation_fraction'), 'validation_fraction', 0, 1)
    if fraction <= 0 or fraction + validation >= 1:
        raise EducationError('Use positive train_fraction and leave a positive test share.', 'dataset_error')
    unassigned = [index for index, row in enumerate(records) if row.get('split') is None]
    random.Random(seed).shuffle(unassigned)
    train_count, validation_count = int(len(unassigned) * fraction), int(len(unassigned) * validation)
    if unassigned:
        train_count = max(1, train_count)
    indices = {name: [] for name in ('train', 'validation', 'test')}
    for position, index in enumerate(unassigned):
        records[index]['split'] = 'train' if position < train_count else 'validation' if position < train_count + validation_count else 'test'
    for index, row in enumerate(records):
        indices[row['split']].append(index)
    if not indices['train']:
        raise EducationError('The post-training data has no training records.', 'dataset_error')
    examples, token_rows, unknown, target_count = [], [], 0, 0
    for index, row in enumerate(records):
        if task['dataset'] == 'conversations':
            ids, mask = conversation_tokens(row['messages'], tokenizer)
            prepared = supervised_examples(ids, mask, context_length)
            for value in prepared:
                value.update(record_index=index, split=row['split'])
            token_rows.extend(prepared)
            unknown += sum(value['target'] == UNK_ID for value in prepared)
            target_count += len(prepared)
            for value in prepared[:min(2, len(prepared))]:
                if len(examples) >= 12:
                    break
                examples.append(dict(input_ids=value['input_ids'], input_tokens=token_pieces(value['input_ids'], tokenizer),
                    target_ids=[-100] * (context_length - 1) + [value['target']],
                    target_tokens=['—'] * (context_length - 1) + token_pieces([value['target']], tokenizer),
                    loss_mask=[False] * (context_length - 1) + [True], input_assistant_mask=value['input_assistant_mask'],
                    split=row['split'], record_index=index, target_is_assistant=True))
        elif task['dataset'] == 'preferences':
            row['chosen_prefix'], row['chosen_ids'] = response_tokens(row['prompt'], row['chosen'], tokenizer)
            row['rejected_prefix'], row['rejected_ids'] = response_tokens(row['prompt'], row['rejected'], tokenizer)
            unknown += sum(value == UNK_ID for name in ('chosen_ids', 'rejected_ids') for value in row[name])
            target_count += len(row['chosen_ids']) + len(row['rejected_ids'])
        else:
            row['prefix_ids'], row['answer_ids'] = response_tokens(row['prompt'], row['answer'], tokenizer)
            unknown += sum(value == UNK_ID for value in row['answer_ids'])
            target_count += len(row['answer_ids'])
    manifest = [dict(record=index, split=row['split'], source=source, sha256=_hash({key: value for key, value in row.items() if not key.endswith('_ids') and not key.endswith('_prefix')})) for index, row in enumerate(records)]
    fingerprint = _hash(dict(records=records, tokenizer=tokenizer, context_length=context_length, protocol=DATA_PROTOCOL))
    split_counts = {name: dict(records=len(values), examples=sum(row['split'] == name for row in token_rows) if token_rows else len(values)) for name, values in indices.items()}
    preview = dict(family='language', dataset=task['dataset'], vocab_size=tokenizer['vocab_size'], tokenizer_state=copy.deepcopy(tokenizer),
                   context_length=context_length, examples=examples, splits=split_counts, source_manifest=manifest,
                   source=source, fingerprint=fingerprint, source_fingerprint=_hash(manifest),
                   protocol=DATA_PROTOCOL, assistant_mask_definition='Only assistant content and assistant EOS are targets. Role headers, system/user turns and padding are excluded.',
                   unknown_assistant_targets=unknown, assistant_targets=target_count,
                   data_description='Synthetic integer addition with a local exact verifier; no external dataset, teacher or reward service is downloaded.' if source == 'synthetic_offline_v1' else 'Explicit locally supplied records.',
                   preferences=[dict(prompt=row['prompt'], chosen=row['chosen'], rejected=row['rejected'], split=row['split']) for row in records[:12]] if task['dataset'] == 'preferences' else [],
                   arithmetic=[dict(prompt=row['prompt'], answer=row['answer'], split=row['split']) for row in records[:12]] if task['dataset'] == 'arithmetic' else [])
    return dict(records=records, indices=indices, examples=token_rows, tokenizer=tokenizer, preview=preview,
                fingerprint=fingerprint, source_fingerprint=preview['source_fingerprint'], source_manifest=manifest,
                context_length=context_length)
