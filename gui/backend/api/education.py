"""Chapter projects, inspectable attempts, and explicitly requested local model use."""
import json
from pathlib import Path
import subprocess
import uuid
import zipfile
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask
from pydantic import BaseModel, ConfigDict, Field

from education_store import DraftConflict, StateConflict, get_education_store
from education_process import ROOT, get_education_processes

router = APIRouter()


class Draft(BaseModel):
    model_config = ConfigDict(extra='ignore')
    chapter_id: str
    curriculum_version: str = '4'
    name: str = ''
    graph: dict = Field(default_factory=lambda: dict(nodes=[], edges=[]))
    task: dict = Field(default_factory=dict)
    training: dict = Field(default_factory=dict)


class EditDraft(Draft):
    expected_revision: int


class Attempt(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: str
    graph: dict
    task: dict
    training: dict
    resume_run_id: str | None = None
    resume_checkpoint: str | None = None


class Prediction(BaseModel):
    inputs: list[list[float]]


class NeuronInspection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    inputs: list[Annotated[float, Field(strict=True, allow_inf_nan=False)]]
    node_id: str = Field(min_length=1, strict=True)
    neuron_index: int = Field(ge=0, strict=True)
    input_start: int = Field(default=0, ge=0, strict=True)
    input_count: int = Field(default=16, ge=1, le=64, strict=True)


class Preview(BaseModel):
    task: dict
    seed: int
    family: Literal['language', 'classification'] | None = None
    base_run_id: str | None = None


class DatasetExamples(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task: dict
    seed: int = Field(ge=0, strict=True)
    offset: int = Field(default=0, ge=0, strict=True)
    limit: int = Field(default=12, ge=1, le=64, strict=True)
    split: Literal['train', 'validation', 'test'] | None = None
    label: int | None = Field(default=None, ge=0, strict=True)


class Generation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    prompt: str
    prompt_mode: Literal['raw', 'assistant'] | None = None
    max_new_tokens: int = Field(ge=1, strict=True)
    temperature: float = Field(ge=0, allow_inf_nan=False)
    seed: int = Field(ge=0, strict=True)
    top_k: int | None = Field(default=None, ge=1, strict=True)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    checkpoint: Literal['initial', 'final'] | None = None
    use_cache: bool | None = Field(default=None, strict=True)
    padding_protocol: Literal['fixed_left_padding', 'compact_causal'] | None = None
    precision: Literal['float32', 'bfloat16', 'float16'] | None = None
    quantization: Literal['none', 'dynamic_int8'] | None = None
    attention_backend: Literal['manual', 'sdpa'] | None = None
    device: Literal['cpu', 'cuda'] | None = None


class Speculation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    draft_run_id: str = Field(min_length=1)
    prompt: str
    max_new_tokens: int = Field(ge=1, strict=True)
    draft_tokens: int = Field(ge=1, strict=True)
    seed: int = Field(ge=0, strict=True)
    device: Literal['cpu', 'cuda'] = 'cpu'


class ProfileOptions(BaseModel):
    model_config = ConfigDict(extra='forbid')
    checkpoint: Literal['initial', 'final'] | None = None
    prompt_mode: Literal['raw', 'assistant'] | None = None
    use_cache: bool | None = Field(default=None, strict=True)
    padding_protocol: Literal['fixed_left_padding', 'compact_causal'] | None = None
    precision: Literal['float32', 'bfloat16', 'float16'] | None = None
    quantization: Literal['none', 'dynamic_int8'] | None = None
    attention_backend: Literal['manual', 'sdpa'] | None = None
    device: Literal['cpu', 'cuda'] | None = None


class ProfileScenario(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str | None = None
    options: ProfileOptions


class Profile(BaseModel):
    model_config = ConfigDict(extra='forbid')
    prompt: str
    checkpoint: Literal['initial', 'final'] | None = None
    prompt_mode: Literal['raw', 'assistant'] | None = None
    max_new_tokens: int = Field(ge=1, strict=True)
    seed: int = Field(ge=0, strict=True)
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    repetitions: int | None = Field(default=None, ge=1, strict=True)
    padding_protocol: Literal['fixed_left_padding', 'compact_causal'] | None = None
    device: Literal['cpu', 'cuda'] | None = None
    scenarios: list[ProfileScenario] = Field(min_length=1)


class Inspection(ProfileOptions):
    prompt: str
    head: int | None = Field(default=None, ge=0, strict=True)
    query_position: int | None = Field(default=None, ge=0, strict=True)
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    top_k: int | None = Field(default=None, ge=1, strict=True)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)


class Comparison(BaseModel):
    model_config = ConfigDict(extra='forbid')
    run_a: str
    run_b: str


class Verification(Comparison):
    kind: Literal['resume_equivalence']


class AcknowledgeAchievements(BaseModel):
    model_config = ConfigDict(extra='forbid')
    award_ids: list[str]


class CurriculumStateChanges(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_revision: int = Field(ge=0, strict=True)
    changes: dict = Field(max_length=128)


@router.get('/state')
def curriculum_state():
    return get_education_store().curriculum_state()


@router.patch('/state')
def update_curriculum_state(request: CurriculumStateChanges):
    try:
        return get_education_store().save_curriculum_state(request.changes, request.expected_revision)
    except StateConflict as error:
        raise HTTPException(409, dict(message='Saved curriculum progress changed in another client. Reload before saving.', current=error.current))
    except ValueError as error:
        raise HTTPException(422, str(error))


@router.get('/achievements')
def achievements():
    return get_education_store().achievement_catalog()


@router.post('/achievements/acknowledge')
def acknowledge_achievements(request: AcknowledgeAchievements):
    try:
        return get_education_store().acknowledge_achievements(request.award_ids)
    except KeyError:
        raise HTTPException(404, 'Achievement award not found.')


@router.post('/dataset-preview')
def preview_dataset(request: Preview):
    try:
        if request.task.get('dataset') in {'conversations', 'preferences', 'arithmetic'}:
            if not request.base_run_id:
                raise HTTPException(422, 'Select a saved base model before preparing post-training data.')
            checkpoint = get_education_processes().language_checkpoint(request.base_run_id)
            return get_education_processes().preview(request.task, request.seed, 'language', post_checkpoint=checkpoint)
        return get_education_processes().preview(request.task, request.seed, request.family)
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/dataset-examples')
def dataset_examples(request: DatasetExamples):
    if request.task.get('dataset') not in {'digits', 'circles', 'mnist', 'fashion_mnist'}:
        raise HTTPException(422, 'Select a numerical dataset for this image/example page.')
    try:
        return get_education_processes().examples(request.task, request.seed,
            **request.model_dump(exclude={'task', 'seed'}))
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


def require_project(id):
    try:
        return get_education_store().project(id)
    except KeyError:
        raise HTTPException(404, 'Chapter project not found.')


def require_run(id):
    try:
        return get_education_store().run(id)
    except KeyError:
        raise HTTPException(404, 'Chapter attempt not found.')


@router.get('/projects')
def projects():
    return dict(projects=get_education_store().projects())


@router.post('/projects')
def create_project(request: Draft):
    if request.chapter_id not in {f'{number:02}' for number in range(1, 45)}:
        raise HTTPException(422, 'This chapter workshop is not yet available.')
    return get_education_store().save_project(request.model_dump())


@router.get('/projects/{id}')
def project(id: str):
    return require_project(id)


@router.put('/projects/{id}')
def update_project(id: str, request: EditDraft):
    current = require_project(id)
    if request.chapter_id != current['chapter_id']:
        raise HTTPException(422, 'The chapter associated with this project cannot change.')
    try:
        return get_education_store().save_project(request.model_dump(exclude={'expected_revision'}), id, request.expected_revision)
    except DraftConflict as error:
        raise HTTPException(409, dict(message='This project changed in another client. Reload before saving.', current=error.current))


@router.get('/runs')
def runs(project_id: str | None = None, chapter_id: str | None = None):
    if chapter_id is not None and chapter_id not in {f'{number:02}' for number in range(1, 45)}:
        raise HTTPException(422, 'Choose an existing curriculum chapter.')
    return dict(runs=get_education_store().runs(project_id, chapter_id))


@router.get('/comparisons')
def compare(run_a: str, run_b: str):
    from education.comparison import compare_runs
    return compare_runs(require_run(run_a), require_run(run_b))


@router.post('/comparisons')
def save_comparison(request: Comparison):
    if request.run_a == request.run_b:
        raise HTTPException(422, 'Select two distinct attempts.')
    result = compare(request.run_a, request.run_b)
    return persist_inference(request.run_b, result, request.model_dump(), 'comparison')


@router.post('/verifications')
def verify(request: Verification):
    a, b = require_run(request.run_a), require_run(request.run_b)
    if request.run_a == request.run_b:
        raise HTTPException(422, 'Select two distinct attempts.')
    if a['project_id'] != b['project_id']:
        raise HTTPException(422, 'Select a continuous baseline and a resumed attempt from the same project.')
    if any(record['status'] != 'completed' for record in (a, b)):
        raise HTTPException(409, 'Wait for two completed attempts before checking their final checkpoints.')
    store = get_education_store()
    lineage, seen, parent = [], {b['id']}, b.get('request', {}).get('resume_run_id')
    while parent:
        if parent in seen:
            raise HTTPException(422, 'The saved resume lineage contains a cycle.')
        seen.add(parent)
        ancestor = require_run(parent)
        if ancestor['project_id'] != b['project_id']:
            raise HTTPException(422, 'Every ancestor must belong to this project.')
        lineage.append(ancestor)
        parent = ancestor.get('request', {}).get('resume_run_id')
    b = {**b, '_verification_lineage': lineage}
    if not all((store.output(record['id']) / 'checkpoint.pt').is_file() for record in (a, b)):
        raise HTTPException(409, 'Both attempts need a saved final checkpoint.')
    try:
        result = get_education_processes().verify(a, b)
        return persist_inference(b['id'], result, request.model_dump(), 'verification')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/runs')
def start(request: Attempt):
    require_project(request.project_id)
    store = get_education_store()
    record = store.create_run(request.model_dump(exclude_none=True))
    try:
        get_education_processes().start(record)
    except Exception as error:
        details = dict(code='launch_error', message=f'{type(error).__name__}: {error}')
        store.update_run(record['id'], status='error', error=details)
        store.append(record['id'], dict(type='status', status='error', error=details))
    return store.run(record['id'])


@router.get('/runs/{id}')
def run(id: str):
    return require_run(id)


@router.get('/runs/{id}/log')
def log(id: str):
    require_run(id)
    path = get_education_store().output(id) / 'process.log'
    if not path.is_file():
        return Response('', media_type='text/plain')
    limit = 64 * 1024
    with path.open('rb') as handle:
        handle.seek(0, 2)
        size = handle.tell()
        handle.seek(max(0, size - limit))
        content = handle.read(limit)
    prefix = '[Log truncated / Journal tronqué: last 64 KiB / derniers 64 Kio]\n' if size > limit else ''
    return Response(prefix + content.decode('utf-8', errors='replace'), media_type='text/plain',
                    headers={'X-Content-Type-Options': 'nosniff'})


@router.post('/runs/{id}/stop')
def stop(id: str):
    require_run(id)
    if not get_education_processes().stop(id):
        raise HTTPException(409, 'This attempt is no longer active.')
    return dict(id=id, status='stopping')


@router.post('/runs/{id}/predict')
def predict(id: str, request: Prediction):
    record = require_run(id)
    if record.get('family') == 'language':
        raise HTTPException(422, 'Use the text generation or inspection action for a language model.')
    checkpoint = get_education_store().output(id) / 'checkpoint.pt'
    if record['status'] in {'starting', 'running', 'stopping'} or not checkpoint.is_file():
        raise HTTPException(409, 'Wait for a saved checkpoint from a finished or stopped attempt.')
    try:
        result = get_education_processes().predict(id, request.inputs)
        return persist_inference(id, result, request.model_dump(), 'predict')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/runs/{id}/inspect-neuron')
def inspect_neuron(id: str, request: NeuronInspection):
    record = require_run(id)
    if record.get('family') == 'language':
        raise HTTPException(422, 'Select a numerical classification checkpoint for neuron inspection.')
    checkpoint = get_education_store().output(id) / 'checkpoint.pt'
    if record['status'] in {'starting', 'running', 'stopping'} or not checkpoint.is_file():
        raise HTTPException(409, 'Wait for a saved checkpoint from a finished or stopped attempt.')
    try:
        options = request.model_dump()
        result = get_education_processes().inspect_neuron(id, options)
        return persist_inference(id, result, options, 'inspect-neuron')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


def require_language_checkpoint(id):
    record = require_run(id)
    if record.get('family') != 'language':
        raise HTTPException(422, 'This attempt is not a language model.')
    if record['status'] in {'starting', 'running', 'stopping'} or not (get_education_store().output(id) / 'checkpoint.pt').is_file():
        raise HTTPException(409, 'Wait for a saved checkpoint from a finished or stopped attempt.')
    return record


def persist_inference(id, result, options, mode):
    store = get_education_store()
    relative = 'inferences/' + uuid.uuid4().hex + '.json'
    path = store.output(id) / relative
    path.parent.mkdir(exist_ok=True)
    result = {**result, 'saved_artifact': relative, 'inference_mode': mode, 'options': options}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)
    event_type = mode if mode in {'profile', 'comparison', 'verification'} else 'inference'
    store.append(id, dict(type=event_type, mode=mode, artifact=relative,
                          prompt=options.get('prompt', ''), generated_tokens=len(result.get('generated_ids', [])), phase='evaluation'))
    return result


@router.post('/runs/{id}/generate')
def generate(id: str, request: Generation):
    require_language_checkpoint(id)
    try:
        options = request.model_dump(exclude_none=True)
        result = get_education_processes().generate(id, options)
        return persist_inference(id, result, options, 'generate')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/runs/{id}/inspect')
def inspect(id: str, request: Inspection):
    require_language_checkpoint(id)
    try:
        options = request.model_dump(exclude_none=True)
        result = get_education_processes().generate(id, options, inspect=True)
        return persist_inference(id, result, options, 'inspect')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/runs/{id}/speculate')
def speculate(id: str, request: Speculation):
    require_language_checkpoint(id)
    require_language_checkpoint(request.draft_run_id)
    try:
        options = request.model_dump(exclude={'draft_run_id'})
        result = get_education_processes().speculate(id, request.draft_run_id, options)
        return persist_inference(id, result, request.model_dump(), 'speculate')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.post('/runs/{id}/profile')
def profile(id: str, request: Profile):
    require_language_checkpoint(id)
    try:
        options = request.model_dump(exclude_none=True)
        return persist_inference(id, get_education_processes().profile(id, options), options, 'profile')
    except (ValueError, subprocess.TimeoutExpired) as error:
        raise HTTPException(422, str(error))


@router.get('/runs/{id}/artifacts/{name:path}')
def artifact(id: str, name: str):
    require_run(id)
    output = get_education_store().output(id).resolve()
    path = (output / name).resolve()
    if not path.is_relative_to(output) or path.suffix != '.json' or not path.is_file():
        raise HTTPException(404, 'Observation artifact not found.')
    return FileResponse(path, media_type='application/json')


@router.get('/runs/{id}/export')
def export(id: str):
    record = require_run(id)
    checkpoint = get_education_store().output(id) / 'checkpoint.pt'
    if record['status'] in {'starting', 'running', 'stopping'} or not checkpoint.is_file():
        raise HTTPException(409, 'This attempt has no finished checkpoint to export.')
    archive_path = checkpoint.parent / ('export-' + uuid.uuid4().hex + '.zip')
    try:
        build_export(archive_path, checkpoint, record)
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise
    return FileResponse(archive_path, media_type='application/zip', filename=f'chapter-model-{id}.zip',
                        background=BackgroundTask(archive_path.unlink, missing_ok=True))


def build_export(path, checkpoint, record):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
        archive.write(checkpoint, 'checkpoint.pt')
        archive.writestr('manifest.json', json.dumps(dict(schema_version=1, run_id=record['id'],
            family=record.get('family', 'classification'),
            metric_definition=record['metric_definition'], graph=record['request']['graph'],
            task={k:v for k,v in record['request']['task'].items()
                  if k not in {'personal_samples', 'documents', 'text', 'conversations', 'preferences', 'arithmetic'}},
            training=record['request']['training']), ensure_ascii=False, indent=2))
        for path in (ROOT / 'src/education').rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py', '.gz', '.csv', '.md', '.txt'}:
                archive.write(path, str(path.relative_to(ROOT / 'src')))
        if record.get('family') == 'language':
            archive.writestr('generate.py', "import json, sys\nfrom pathlib import Path\nfrom education.language_training import predict\nprint(json.dumps(predict(Path(__file__).parent / 'checkpoint.pt', json.load(open(sys.argv[1]))), ensure_ascii=False))\n")
            assistant = record['request']['training'].get('stage') in {'sft', 'lora', 'qlora', 'dpo', 'grpo', 'distillation'}
            archive.writestr('options.json', json.dumps(dict(prompt='2+3=' if assistant else 'Ada',
                prompt_mode='assistant' if assistant else 'raw', max_new_tokens=20, temperature=0,
                seed=42, device='cpu'), ensure_ascii=False, indent=2))
            archive.writestr('README.txt', 'Français\nInstaller PyTorch dans un environnement Python, puis lancer : python generate.py options.json\nModifier options.json pour choisir le texte de départ, le budget de tokens, la température, la graine et le périphérique. Pour reproduire un essai, recopier ses options enregistrées.\nLe format assistant prépare la question et les en-têtes de rôles comme pendant l’adaptation supervisée. Le format raw continue directement le texte fourni.\nLe checkpoint conserve la construction, les poids, les éventuels adaptateurs et le tokenizer. Aucun autre checkpoint de modèle n’est nécessaire. Les documents sources et les exemples d’adaptation restent dans l’historique local ; le vocabulaire appris peut contenir des fragments de ces textes. Examiner ces éléments avant un partage.\n\nEnglish\n' + 'Install PyTorch in a Python environment, then run: python generate.py options.json\nEdit the supplied options.json to change the prompt, token budget, temperature, seed or device.\nThe assistant prompt mode encodes the user question and role headers with the same segment boundaries used for supervised adaptation. Raw mode continues the prompt directly.\nThe checkpoint contains the trained graph, weights, adapters when present, and tokenizer. It does not need another model checkpoint. Raw source documents and adaptation records stay in the local run history. The trained vocabulary can contain text fragments learned from those documents; inspect it before sharing. Text and tensor captures are computed by this model.\n')
        else:
            archive.writestr('predict.py', "import json, sys\nfrom pathlib import Path\nfrom education.engine import predict\nprint(json.dumps(predict(Path(__file__).parent / 'checkpoint.pt', json.load(open(sys.argv[1])))))\n")
            archive.writestr('README.txt', 'Français\nInstaller PyTorch dans un environnement Python, puis lancer : python predict.py inputs.json\nCréer inputs.json avec un tableau de lignes : 784 pixels bruts de 0 à 255 pour MNIST et Fashion-MNIST, 64 pixels de 0 à 16 pour les chiffres 8 × 8, ou deux coordonnées pour les cercles. Les pixels suivent l’ordre des lignes de l’image.\nLe checkpoint conserve la préparation et les noms des classes. La prédiction ne télécharge pas le jeu d’entraînement. Cette archive est un modèle local ; son partage reste volontaire.\n\nEnglish\n' + 'Install PyTorch in a Python environment, then run: python predict.py inputs.json\nInputs are a JSON array of rows: 784 raw pixels (0..255) for MNIST and Fashion-MNIST, 64 raw pixels (0..16) for the legacy digits dataset, or two coordinates for circles. Image pixels are flattened in row order. Saved preprocessing and class labels are included in the checkpoint. Prediction does not download the training dataset.\nThis checkpoint is a local model artifact; share it only when you choose.\n')
