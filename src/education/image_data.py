"""Verified IDX image corpora, kept on the backend as compact byte tensors.

Resources and checksum values follow the official torchvision MNIST dataset
definitions. No TorchVision dependency or downloaded executable code is used.
Only explicitly requested image pages are converted to JSON by the engine.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import math
import os
from pathlib import Path
import struct
import tempfile
from urllib.request import urlopen

import torch

from .engine import EducationError, _float, _int, _required, _hash

IMAGE_DATASETS = {'mnist', 'fashion_mnist'}
FILES = ('train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
         't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz')
RESOURCES = {
    'mnist': dict(base='https://ossci-datasets.s3.amazonaws.com/mnist/',
        md5=('f68b3c2dcbeaaa9fbdd348bbdeb94873', 'd53e105ee54ea40749a09fcbcd1e9432',
             '9fb629c4189551a2d022fa330f9573f3', 'ec29112dd5afa0611ce80d1b7f02629c'),
        source='MNIST · Yann LeCun, Corinna Cortes and Christopher J. C. Burges',
        class_labels=[str(value) for value in range(10)]),
    'fashion_mnist': dict(base='https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/',
        md5=('8d4fb7e6c68d591d4c3dfef9ec88bf0d', '25c81989df183df01b3e8a0aad5dffbe',
             'bef4ecab320f06d8554ea6380940ec79', 'bb300cfdad3c16e7a12a480ee83cd310'),
        source='Fashion-MNIST · Zalando Research · Han Xiao, Kashif Rasul and Roland Vollgraf',
        class_labels=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']),
}


def cache_directory():
    explicit = os.environ.get('LLMLAB_IMAGE_DATA_DIR')
    if explicit:
        return Path(explicit)
    return Path(os.environ.get('LLMLAB_DATA_DIR', Path.home()/'.cache'/'llm-lab'))/'image-datasets'


def _digest(path):
    result = hashlib.md5(usedforsecurity=False)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def ensure_corpus(dataset):
    try:
        import fcntl
    except ImportError:
        fcntl = None
    if dataset not in RESOURCES:
        raise EducationError('Choose MNIST or Fashion-MNIST.', 'dataset_error')
    directory = cache_directory()/dataset
    directory.mkdir(parents=True, exist_ok=True)
    resource = RESOURCES[dataset]
    with (directory/'.download.lock').open('a') as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        for filename, expected in zip(FILES, resource['md5']):
            target = directory/filename
            if target.is_file() and _digest(target) == expected:
                continue
            # Preparation and training are explicit actions. Cache misses fetch
            # only these four fixed, public, checksum-verified data resources.
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=directory, suffix='.download', delete=False) as handle:
                    temporary = Path(handle.name)
                    with urlopen(resource['base']+filename, timeout=90) as response:
                        for chunk in iter(lambda: response.read(1024*1024), b''):
                            handle.write(chunk)
                if _digest(temporary) != expected:
                    raise EducationError(f'Checksum mismatch for {dataset}/{filename}.', 'dataset_integrity')
                temporary.replace(target)
            except EducationError:
                raise
            except Exception as error:
                raise EducationError(f'Could not prepare {dataset}. Check the data download connection, then prepare again: {error}', 'dataset_unavailable') from error
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    return directory


def _idx(path, dimensions):
    try:
        with gzip.open(path, 'rb') as stream:
            header = stream.read(4+4*dimensions)
            if len(header) != 4+4*dimensions:
                raise ValueError('truncated IDX header')
            magic, *shape = struct.unpack('>'+'I'*(dimensions+1), header)
            if magic != 0x800+dimensions or any(value <= 0 for value in shape):
                raise ValueError('invalid unsigned-byte IDX header')
            count = 1
            for value in shape:
                count *= value
            contents = bytearray(stream.read(count+1))
            if len(contents) != count:
                raise ValueError('IDX payload length does not match its shape')
            return torch.frombuffer(contents, dtype=torch.uint8).reshape(shape)
    except (OSError, ValueError, struct.error) as error:
        raise EducationError(f'Invalid image data in {path.name}: {error}', 'dataset_integrity') from error


def read_corpus(dataset):
    directory = ensure_corpus(dataset)
    train_images, train_labels = _idx(directory/FILES[0], 3), _idx(directory/FILES[1], 1)
    test_images, test_labels = _idx(directory/FILES[2], 3), _idx(directory/FILES[3], 1)
    if (train_images.shape != (60000, 28, 28) or test_images.shape != (10000, 28, 28)
            or train_labels.shape != (60000,) or test_labels.shape != (10000,)
            or int(train_labels.max()) > 9 or int(test_labels.max()) > 9):
        raise EducationError('The verified corpus must contain 60,000 training and 10,000 test images, with ten labels.', 'dataset_integrity')
    return torch.cat((train_images.flatten(1), test_images.flatten(1))), torch.cat((train_labels, test_labels)).long(), 60000


class ImageValues:
    """Materialize float values for a requested minibatch, not the whole corpus."""
    def __init__(self, raw, assignments, seed, noise, normalization):
        self.raw, self.assignments = raw, assignments
        self.seed, self.noise, self.normalization = seed, noise, normalization
        self.shape, self.dtype = raw.shape, torch.float32

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, index):
        values = self.raw[index].float()
        if self.noise:
            indexes = torch.arange(len(self.raw))[index].reshape(-1).tolist()
            flat = values.reshape(-1, self.shape[1])
            # Per-image random streams keep noise independent of page size,
            # minibatch order and resume boundaries.
            for position, source in enumerate(indexes):
                if self.assignments[source] == 'train':
                    generator = torch.Generator().manual_seed((self.seed+source*1_000_003) % (2**63-1))
                    flat[position].add_(torch.randn(self.shape[1], generator=generator)*self.noise)
            values.clamp_(0, 255)
        return values.div_(255) if self.normalization == 'unit' else values


def prepare_image_dataset(task, seed):
    dataset = _required(task, 'dataset')
    normalization = _required(task, 'normalization')
    if normalization not in {'unit', 'none'}:
        raise EducationError('Choose unit or none for normalization.', 'dataset_error')
    train_fraction = _float(_required(task, 'train_fraction'), 'train_fraction', 0, 1)
    val_fraction = _float(_required(task, 'validation_fraction'), 'validation_fraction', 0, 1)
    if train_fraction <= 0 or not math.isclose(train_fraction+val_fraction, 1, rel_tol=0, abs_tol=1e-8):
        raise EducationError('For MNIST/Fashion-MNIST, training and validation fractions must total 1 (for example 0.9 and 0.1). They divide the official training pool; the official test stays separate.', 'dataset_error')
    noise = _float(_required(task, 'noise'), 'noise', 0)
    _int(seed, 'seed', 0)
    generator = torch.Generator().manual_seed(seed)
    if task.get('only_personal', False):
        raw, targets, official_training = torch.empty((0, 784), dtype=torch.uint8), torch.empty(0, dtype=torch.long), 0
    else:
        raw, targets, official_training = read_corpus(dataset)
    official_test = len(raw)-official_training
    assignments = [None]*official_training + ['test']*(len(raw)-official_training)
    personal, labels = [], []
    for item in task.get('personal_samples', []):
        values, label = item.get('inputs'), item.get('label')
        if not isinstance(values, list) or len(values) != 784:
            raise EducationError('Each image needs 784 pixel values.', 'dataset_error')
        values = [_float(value, 'pixel', 0, 255) for value in values]
        label = _int(label, 'label', 0)
        if label >= 10:
            raise EducationError('The image label must be between zero and nine.', 'dataset_error')
        split = item.get('split')
        if split not in {None, 'train', 'validation', 'test'}:
            raise EducationError('Choose train, validation or test.', 'dataset_error')
        personal.append(values); labels.append(label); assignments.append(split)
    if personal:
        # Personal grayscale inputs can contain fractional intensity values.
        raw = torch.cat((raw.float(), torch.tensor(personal, dtype=torch.float32)))
        targets = torch.cat((targets, torch.tensor(labels, dtype=torch.long)))
    if not len(raw):
        raise EducationError('Add labeled examples before starting.', 'dataset_error')
    ratio = train_fraction
    by_label = []
    for label in range(10):
        indexes = torch.nonzero(targets == label).flatten().tolist()
        indexes = [index for index in indexes if assignments[index] is None]
        by_label.append(indexes)
    amounts = [len(indexes)*ratio for indexes in by_label]
    quotas = [int(amount) for amount in amounts]
    unassigned = sum(map(len, by_label))
    total_train = min(unassigned, max(1, round(unassigned*ratio))) if unassigned else 0
    remainders = sorted(range(10), key=lambda label: (-(amounts[label]-quotas[label]), label))
    for label in remainders[:total_train-sum(quotas)]:
        quotas[label] += 1
    for label, indexes in enumerate(by_label):
        order = torch.randperm(len(indexes), generator=generator).tolist()
        count_train = quotas[label]
        for position, offset in enumerate(order):
            assignments[indexes[offset]] = 'train' if position < count_train else 'validation'
    indices = {split: torch.tensor([index for index, value in enumerate(assignments) if value == split], dtype=torch.long)
               for split in ('train', 'validation', 'test')}
    if not len(indices['train']):
        raise EducationError('The training split is empty.', 'dataset_error')
    counts = {split: {str(label): int((targets[index] == label).sum()) for label in range(10)} for split, index in indices.items()}
    assignment_digest = hashlib.sha256(bytes({'train': 0, 'validation': 1, 'test': 2}[value] for value in assignments)).hexdigest()
    fingerprint = _hash(dict(task=task, seed=seed, data_version='official-idx-byte-v1', dataset=dataset,
                             resources=list(zip(FILES, RESOURCES[dataset]['md5'])), assignments=assignment_digest))
    metadata = dict(image=dict(width=28, height=28, pixel_max=255),
                    class_labels=copy.deepcopy(RESOURCES[dataset]['class_labels']),
                    official_splits=dict(train=official_training, test=official_test),
                    protocol='personal_explicit_splits_v1' if task.get('only_personal') else 'official_test_held_out_stratified_training_validation_v1',
                    split_scope='Personal examples keep their explicitly assigned splits. Unassigned personal examples are divided between training and validation.' if task.get('only_personal') else 'Training and validation divide the official 60,000-image training pool; the original 10,000-image test is held out. Personal examples keep their separately assigned splits.')
    return dict(raw=ImageValues(raw, assignments, seed, noise, 'none') if noise else raw,
        inputs=ImageValues(raw, assignments, seed, noise, normalization), targets=targets, indices=indices,
        assignments=assignments, classes=10, features=784, class_counts=counts, fingerprint=fingerprint,
        source=RESOURCES[dataset]['source'], **metadata)
