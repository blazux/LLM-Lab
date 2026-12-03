"""Prepare a local bilingual Qwen4-preview experiment, without starting training.

Input files contain JSON objects with a string ``text`` field, one per line.
The shared tokenizer is fitted only on the deduplicated training snapshot.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from experiments.data import digest, documents, prepare_data, prepare_tokenizer
from experiments.recipe import dumps_recipe, load_recipe

DIMENSIONS = dict(d_model=704, n_layers=16, n_heads=24, n_kv_heads=2, d_ff=176, max_seq_len=512)
VOCABULARY_SIZE = 8192
EXPECTED_PARAMETERS = 204_629_744


def architecture(eos_token_id, sequence_length=512):
    """Build the executable graph; n-gram resets use the actual tokenizer EOS."""
    from model.modern_templates import modern_template
    values = modern_template('qwen4_preview', dimensions={**DIMENSIONS, 'max_seq_len':sequence_length})

    def visit(graph):
        for node in graph['nodes']:
            if node['kind'] == 'ngram':
                node['params']['eos_id'] = eos_token_id
            if 'body' in node:
                visit(node['body'])

    visit(values['assembly'])
    return values


def recipe(train, validation, *, tokenizer_path=None, eos_token_id=1, sequence_length=512,
           steps=200, batch_size=1, accumulation=1, seed=42, device='cuda', license='other'):
    interval = max(1, min(50, steps // 4))
    return dict(version=1,
        experiment=dict(name='Small Qwen4 preview · English and French',seed=seed,device=device,threads=4),
        data=dict(format='jsonl',train=str(train),validation=str(validation)),
        tokenizer=(dict(type='existing',path=str(tokenizer_path)) if tokenizer_path is not None else
                   dict(type='byte_bpe',vocab_size=VOCABULARY_SIZE,min_frequency=2)),
        model=architecture(eos_token_id,sequence_length),
        training=dict(max_steps=steps,batch_size=batch_size,gradient_accumulation_steps=accumulation,
            optimizer='adamw',lr=.0003,adamw_beta2=.95,weight_decay=.1,grad_clip=1.,
            scheduler='cosine',warmup_steps=min(50,steps//10),eval_every=interval,eval_steps=4,
            gradient_checkpointing=False,use_compile=False,use_8bit_optimizer=False,
            use_doc_masks=True,save_best_only=False,z_loss_weight=0.),
        evaluation=dict(prompts=['The child found',"L'enfant trouva"],max_new_tokens=32,temperature=.8,top_p=.9),
        export=dict(enabled=True,model_name='Small bilingual Qwen4 preview',
            description='A randomly initialized text backbone based on Qwen3.8-Flash-Next, trained on a selected English/French corpus. Not an official Qwen checkpoint or an instruction model.',
            license=license))


def document_key(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def language_validation(source, validation, output):
    """Keep named evaluation subsets within the already held-out snapshot."""
    available = {document_key(text) for text in documents(validation, 'jsonl')}
    seen = set()
    with output.open('w', encoding='utf-8') as handle:
        for text in documents(source, 'jsonl'):
            if not isinstance(text, str):
                raise ValueError('Language validation documents must be strings.')
            text = text.strip()
            if not text:
                continue
            key = document_key(text)
            if key not in available:
                raise ValueError('Every language-validation document must belong to the prepared merged validation split, without training overlap.')
            if key not in seen:
                handle.write(json.dumps(dict(text=text),ensure_ascii=False)+'\n')
                seen.add(key)
    if not seen:
        raise ValueError('Language validation must contain at least one held-out document.')
    return dict(path=str(output),documents=len(seen),sha256=digest(output),source_sha256=digest(source))


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def prepare(args):
    from config import ModelConfig, TrainingConfig
    inputs = {name:Path(getattr(args,name)).resolve() for name in ['train','validation']}
    for name in ['validation_en','validation_fr']:
        source = getattr(args,name)
        if source:
            inputs[name] = Path(source).resolve()
    for source in inputs.values():
        if not source.is_file():
            raise ValueError(f'Local corpus file not found: {source}')
    if inputs['train'] == inputs['validation']:
        raise ValueError('Training and validation must be separate files.')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'preparation.json',dict(status='preparing'))
    try:
        data_config = dict(format='jsonl',train=str(inputs['train']),validation=str(inputs['validation']))
        for name in ['train_documents','validation_documents']:
            if getattr(args,name) is not None:
                data_config[name] = getattr(args,name)
        data = prepare_data(data_config,output/'data')
        tokenizer = prepare_tokenizer(dict(type='byte_bpe',vocab_size=VOCABULARY_SIZE,min_frequency=2),
                                      data['train']['path'],output/'tokenizer')
        if len(tokenizer) != VOCABULARY_SIZE:
            raise ValueError(f'The training corpus produced only {len(tokenizer)} tokenizer entries, below the required {VOCABULARY_SIZE}. Use a larger or more varied training corpus; validation must remain held out.')
        prepared_recipe = recipe(data['train']['path'],data['validation']['path'],
            tokenizer_path=output/'tokenizer',eos_token_id=tokenizer.eos_token_id,
            sequence_length=args.sequence_length,steps=args.steps,batch_size=args.batch_size,
            accumulation=args.accumulation,seed=args.seed,device=args.device,license=args.license)
        if any(len(tokenizer.encode(prompt)) + 1 >= args.sequence_length
               for prompt in prepared_recipe['evaluation']['prompts']):
            raise ValueError('The planned context must leave room for continuation after the evaluation prompts.')
        model = ModelConfig(**prepared_recipe['model'],vocab_size=len(tokenizer),tokenizer_name=str(output/'tokenizer'))
        training = TrainingConfig(**prepared_recipe['training'],
            model_config_path=str(output/'model_config.json'),
            datasets=[dict(name='json',data_files=data['train']['path'])],
            validation_datasets=[dict(name='json',data_files=data['validation']['path'])])
        parameters = model.count_params()  # Virtual meta tensors; no model is materialized on CPU/GPU.
        if parameters != EXPECTED_PARAMETERS:
            raise ValueError(f'This graph has {parameters} parameters; expected {EXPECTED_PARAMETERS}. Check the installed template/runtime before starting training.')
        model.save(str(output/'model_config.json'),also_save_hf=False)
        training.save(str(output/'training_config.json'))
        (output/'recipe.toml').write_text(dumps_recipe(prepared_recipe),encoding='utf-8')
        load_recipe(output/'recipe.toml')
        write_json(output/'training_request.json',dict(model_cfg=asdict(model),training_cfg=asdict(training)))
        evaluation = {}
        for language in ['en','fr']:
            if 'validation_'+language in inputs:
                directory = output/'evaluation'
                directory.mkdir(exist_ok=True)
                evaluation[language] = language_validation(inputs['validation_'+language],
                    data['validation']['path'],directory/(language+'.jsonl'))
        files = {str(path.relative_to(output)):digest(path) for path in sorted(output.rglob('*'))
                 if path.is_file() and path.name != 'preparation.json'}
        report = dict(status='prepared',parameters=parameters,dimensions={**DIMENSIONS,'max_seq_len':args.sequence_length},
            tokenizer=dict(path=str(output/'tokenizer'),vocabulary_size=len(tokenizer),
                           eos_token_id=tokenizer.eos_token_id,fitted_on='train'),
            data=data,language_validation=evaluation,files=files,
            planned_optimizer_updates=args.steps,
            planned_training_tokens=args.steps*args.batch_size*args.accumulation*(args.sequence_length-1),
            output_dir=str(output),model_config=str(output/'model_config.json'),
            training_config=str(output/'training_config.json'),training_request=str(output/'training_request.json'),
            recipe=str(output/'recipe.toml'),training_started=False)
        write_json(output/'preparation.json',report)
        return report
    except BaseException as error:
        write_json(output/'preparation.json',dict(status='failed',error=f'{type(error).__name__}: {error}',training_started=False))
        raise


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',required=True,type=Path,help='Local merged English/French training JSONL.')
    parser.add_argument('--validation',required=True,type=Path,help='Separate merged English/French validation JSONL.')
    parser.add_argument('--output-dir',required=True,type=Path,help='New preparation folder; existing folders are never overwritten.')
    parser.add_argument('--validation-en',type=Path,help='Optional English subset of the merged validation file.')
    parser.add_argument('--validation-fr',type=Path,help='Optional French subset of the merged validation file.')
    parser.add_argument('--train-documents',type=positive)
    parser.add_argument('--validation-documents',type=positive)
    parser.add_argument('--steps',type=positive,default=200,help='Planned optimizer updates; preparation does not execute them.')
    parser.add_argument('--sequence-length',type=positive,default=512)
    parser.add_argument('--batch-size',type=positive,default=1)
    parser.add_argument('--accumulation',type=positive,default=1)
    parser.add_argument('--seed',type=int,default=42,help='Seed used by the generated CLI recipe; the training API does not apply this field.')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda',help='Planned training device; preparation uses neither.')
    parser.add_argument('--license',default='other',help='License identifier for exported weights; choose before publishing.')
    args = parser.parse_args(argv)
    if not 2 <= args.sequence_length <= 32768 or not 0 <= args.seed <= 2147483647:
        parser.error('Sequence length must be 2–32768 and seed 0–2147483647.')
    try:
        print(json.dumps(prepare(args),indent=2,ensure_ascii=False))
        return 0
    except (ValueError,TypeError,OSError,RuntimeError,ImportError,AssertionError) as error:
        print(f'qwen4 preparation: {error}',file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
