"""Inspectable character, UTF-8 byte and byte-pair tokenizers with JSON state.

Learning and encoding are deliberately separate: encoding never extends the
vocabulary, and BPE pairs never cross document boundaries.
"""
from __future__ import annotations

from collections import Counter

SPECIAL_TOKENS = ['<pad>', '<unk>', '<bos>', '<eos>']
PAD_ID, UNK_ID, BOS_ID, EOS_ID = range(4)


class TokenizerError(ValueError):
    code = 'tokenizer_error'


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise TokenizerError(f'{name} must be an integer >= {minimum}.')
    return value


def _piece(value):
    try:
        text = bytes(value).decode('utf-8')
        return text.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t') if text.isprintable() or text in {'\n', '\r', '\t'} else '<0x' + bytes(value).hex() + '>'
    except UnicodeDecodeError:
        return '<0x' + bytes(value).hex() + '>'


def _replace_pair(sequence, pair, replacement):
    result, index = [], 0
    while index < len(sequence):
        if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
            result.append(replacement)
            index += 2
        else:
            result.append(sequence[index])
            index += 1
    return result


def fit_tokenizer(documents: list[str], config: dict) -> dict:
    if not isinstance(documents, list) or not documents or any(not isinstance(text, str) for text in documents):
        raise TokenizerError('Fit the tokenizer on a nonempty list of training documents.')
    kind = config.get('type')
    if not isinstance(kind, str) or kind not in {'character', 'byte', 'bpe'}:
        raise TokenizerError('Choose character, byte or bpe for the tokenizer.')
    state = dict(schema_version=1, type=kind, special_tokens=dict(pad=0, unk=1, bos=2, eos=3),
                 vocab=list(SPECIAL_TOKENS), merges=[], build_trace=[], trained_documents=len(documents))
    if kind == 'character':
        counts = Counter(character for text in documents for character in text)
        characters = sorted(counts, key=lambda character: (-counts[character], character))
        if 'vocab_size' in config:
            requested = _integer(config['vocab_size'], 'vocab_size', 5)
            characters = characters[:requested - 4]
            state['requested_vocab_size'] = requested
        state['vocab'].extend(sorted(characters))
        state['character_counts'] = dict(sorted(counts.items()))
    else:
        state['token_bytes'] = [None] * 4 + [[value] for value in range(256)]
        state['vocab'].extend(_piece([value]) for value in range(256))
        if kind == 'byte':
            if 'vocab_size' in config and config['vocab_size'] != 260:
                raise TokenizerError('The UTF-8 byte tokenizer has exactly 260 tokens: 256 bytes and four special tokens.')
        else:
            requested = _integer(config.get('vocab_size'), 'vocab_size', 260)
            minimum = _integer(config.get('min_frequency', 2), 'min_frequency', 1)
            state.update(requested_vocab_size=requested, min_frequency=minimum)
            sequences = [[4 + value for value in text.encode('utf-8')] for text in documents]
            while len(state['vocab']) < requested:
                counts = Counter(pair for sequence in sequences for pair in zip(sequence, sequence[1:]))
                if not counts:
                    break
                pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
                if count < minimum:
                    break
                index = len(state['vocab'])
                value = state['token_bytes'][pair[0]] + state['token_bytes'][pair[1]]
                before = sum(map(len, sequences))
                sequences = [_replace_pair(sequence, pair, index) for sequence in sequences]
                state['merges'].append(dict(left=pair[0], right=pair[1], id=index, count=count))
                state['token_bytes'].append(value)
                state['vocab'].append(_piece(value))
                state['build_trace'].append(dict(step=len(state['merges']), left=pair[0], right=pair[1],
                    left_piece=state['vocab'][pair[0]], right_piece=state['vocab'][pair[1]], id=index,
                    piece=state['vocab'][index], pair_count=count, tokens_before=before, tokens_after=sum(map(len, sequences))))
    state['vocab_size'] = len(state['vocab'])
    state['training_tokens'] = sum(len(encode(text, state)) for text in documents)
    return state


def encode(text: str, state: dict, add_bos=False, add_eos=False) -> list[int]:
    if not isinstance(text, str):
        raise TokenizerError('Tokenizer input must be text.')
    if state['type'] == 'character':
        vocabulary = {character: index for index, character in enumerate(state['vocab'][4:], 4)}
        result = [vocabulary.get(character, UNK_ID) for character in text]
    else:
        result = [value + 4 for value in text.encode('utf-8')]
        for merge in state.get('merges', []):
            result = _replace_pair(result, (merge['left'], merge['right']), merge['id'])
    return ([BOS_ID] if add_bos else []) + result + ([EOS_ID] if add_eos else [])


def _validate_id(id, state):
    if isinstance(id, bool) or not isinstance(id, int) or id < 0 or id >= len(state['vocab']):
        raise TokenizerError('A token ID is outside this tokenizer vocabulary.')


def decode(ids: list[int], state: dict, skip_special=True) -> str:
    result, buffer = [], bytearray()
    def flush():
        if buffer:
            result.append(buffer.decode('utf-8', errors='replace'))
            buffer.clear()
    for id in ids:
        _validate_id(id, state)
        if id < 4:
            flush()
            if id == UNK_ID or not skip_special:
                result.append(SPECIAL_TOKENS[id])
        elif state['type'] == 'character':
            result.append(state['vocab'][id])
        else:
            buffer.extend(state['token_bytes'][id])
    flush()
    return ''.join(result)


def token_pieces(ids: list[int], state: dict) -> list[str]:
    for id in ids:
        _validate_id(id, state)
    return [state['vocab'][id] for id in ids]


def tokenizer_inspection(state: dict, text: str) -> dict:
    ids = encode(text, state)
    return dict(type=state['type'], text=text, ids=ids, pieces=token_pieces(ids, state),
                decoded=decode(ids, state), vocab_size=len(state['vocab']),
                vocabulary=[dict(id=index, piece=piece, special=index < 4) for index, piece in enumerate(state['vocab'])],
                merges=state.get('merges', []), build_trace=state.get('build_trace', []),
                unknown_tokens=sum(id == UNK_ID for id in ids), special_tokens=state['special_tokens'])
