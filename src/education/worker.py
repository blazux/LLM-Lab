"""Process entry point. No student calculation is executed by the HTTP process."""
import json
import os
from pathlib import Path
import sys
import traceback


def terminate_with_parent():
    """On Linux, stop a calculation even when its API parent is killed abruptly."""
    expected = os.environ.get('LLMLAB_API_PID')
    if sys.platform != 'linux' or expected is None:
        return
    import ctypes
    import signal
    libc = ctypes.CDLL(None, use_errno=True)
    # Run inside the child, avoiding preexec_fn in the threaded HTTP process.
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))
    # The parent may have exited before the death signal was installed.
    if os.getppid() != int(expected):
        os.kill(os.getpid(), signal.SIGTERM)


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    os.replace(temporary, path)


def train(output):
    output = Path(output)
    request = json.loads((output / 'request.json').read_text())
    with (output / 'events.jsonl').open('a', buffering=1) as events:
        def emit(event):
            events.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        try:
            from .tasks import is_language_task, POST_TRAINING_STAGES
            if request.get('training', {}).get('stage') in POST_TRAINING_STAGES:
                from .post_training import run_post_training as run_training
            elif is_language_task(request.get('task')) or request.get('_family') == 'language':
                from .language_training import run_training
            else:
                from .engine import run_training
            result = run_training(request, output, emit, lambda: (output / 'STOP').exists())
            terminal = dict(status=result.get('status', 'completed'), result=result)
        except Exception as error:
            traceback.print_exc()
            fallback = 'out_of_memory' if isinstance(error, MemoryError) or 'out of memory' in str(error).lower() else 'calculation_error'
            details = dict(code=getattr(error, 'code', fallback),
                           message=f'{type(error).__name__}: {error}')
            if getattr(error, 'node_id', None):
                details['node_id'] = error.node_id
            terminal = dict(status='error', error=details)
            emit(dict(type='error', **details))
        atomic_json(output / 'terminal.json', terminal)


def main():
    terminate_with_parent()
    if sys.argv[1] == 'train':
        train(sys.argv[2])
    elif sys.argv[1] == 'predict':
        from .engine import predict
        result = predict(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
        print(json.dumps(result, allow_nan=False))
    elif sys.argv[1] == 'inspect-neuron':
        from .engine import inspect_neuron
        result = inspect_neuron(Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
        print(json.dumps(result, allow_nan=False))
    elif sys.argv[1] == 'preview':
        request = json.loads(Path(sys.argv[2]).read_text())
        from .tasks import is_language_task, POST_TRAINING_DATASETS
        if request.get('task', {}).get('dataset') in POST_TRAINING_DATASETS:
            from .post_training import preview_post_training
            if not request.get('post_checkpoint'):
                raise ValueError('Select a saved base model before preparing these data.')
            result = preview_post_training(request['task'], request['post_checkpoint'], request['seed'])
            print(json.dumps(result, allow_nan=False))
            return
        if is_language_task(request.get('task')) or request.get('family') == 'language':
            from .language_data import preview_language_dataset as preview_dataset
        else:
            if request.get('page') is not None:
                from .engine import dataset_examples
                print(json.dumps(dataset_examples(request['task'], request['seed'], **request['page']), allow_nan=False))
                return
            from .engine import preview_dataset
        print(json.dumps(preview_dataset(request['task'], request['seed']), allow_nan=False))
    elif sys.argv[1] == 'verify':
        from .verification import verify_resume_equivalence
        request = json.loads(Path(sys.argv[2]).read_text())
        result = verify_resume_equivalence(Path(request['checkpoint_a']), Path(request['checkpoint_b']),
                                           request['record_a'], request['record_b'])
        print(json.dumps(result, allow_nan=False))
    elif sys.argv[1] == 'profile':
        from .language_inference import profile_checkpoint
        options = json.loads(Path(sys.argv[3]).read_text())
        print(json.dumps(profile_checkpoint(Path(sys.argv[2]), options), allow_nan=False))
    elif sys.argv[1] == 'speculate':
        from .speculation import speculate
        options = json.loads(Path(sys.argv[3]).read_text())
        draft = options.pop('_draft_checkpoint')
        print(json.dumps(speculate(Path(sys.argv[2]), Path(draft), options), allow_nan=False))
    elif sys.argv[1] in {'generate', 'inspect'}:
        from .language_training import predict, inspect_checkpoint
        options = json.loads(Path(sys.argv[3]).read_text())
        function = inspect_checkpoint if sys.argv[1] == 'inspect' else predict
        print(json.dumps(function(Path(sys.argv[2]), options), allow_nan=False))
    else:
        raise ValueError('Choose train, predict, inspect-neuron, preview, generate, inspect, profile or verify.')


if __name__ == '__main__':
    main()
