"""Local achievement rules evaluated only from durable experiment evidence.

This module deliberately does not import an ML runtime. It does not execute a
student model, treat browser flags as proof, or infer missing measurements.
"""
from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
import math
import re


CATALOG_VERSION = '2'
RULE_VERSION = '1'


def _definition(id, title, description, condition, category='mastery', secret=False):
    return dict(id=id, rule_version=RULE_VERSION, title=dict(zip(('fr', 'en'), title)),
                description=dict(zip(('fr', 'en'), description)),
                condition=dict(zip(('fr', 'en'), condition)), category=category, secret=secret)


DEFINITIONS = [
    _definition('first-training', ('Première expérience menée à terme', 'First completed experiment'),
        ('Un modèle entraîné avec des mesures conservées.', 'A trained model with retained measurements.'),
        ('Terminer un entraînement avec au moins une mise à jour et une perte train finie sur des exemples réellement évalués.', 'Complete training with at least one update and finite training loss on actually evaluated examples.'), 'foundations'),
    _definition('used-model', ('Premier modèle utilisé', 'First model used'),
        ('Une prédiction calculée à partir de son checkpoint.', 'A prediction computed from your checkpoint.'),
        ('Obtenir une prédiction de classification sauvegardée, avec des probabilités finies, depuis une tentative ayant appliqué au moins une mise à jour.', 'Obtain a saved classification prediction with finite probabilities from an attempt that applied at least one update.'), 'foundations'),
    _definition('used-language-model', ('Premier générateur utilisé', 'First generator used'),
        ('Son modèle produit une continuation inspectable.', 'Your model produces an inspectable continuation.'),
        ('Générer et sauvegarder au moins un token depuis une tentative langage ayant appliqué au moins une mise à jour ; une simple inspection ne compte pas.', 'Generate and save at least one token from a language attempt that applied at least one update; inspection alone does not count.'), 'foundations'),
    _definition('compared-runs', ('Deux expériences comparables', 'Two comparable experiments'),
        ('Une comparaison accompagnée de ses conditions.', 'A comparison accompanied by its conditions.'),
        ('Enregistrer une comparaison de deux entraînements terminés dont les données, métrique et protocole d’évaluation sont identiques et connus.', 'Record a comparison of two completed training runs with identical known data, metric and evaluation protocol.'), 'foundations'),
    _definition('resumed-run', ('Entraînement repris', 'Training resumed'),
        ('La reprise poursuit réellement les mises à jour.', 'Resuming actually continues the updates.'),
        ('Reprendre un checkpoint compatible puis terminer avec au moins une mise à jour après l’étape enregistrée dans l’événement de reprise.', 'Resume a compatible checkpoint and complete at least one update beyond the step recorded by the resume event.'), 'foundations'),
    _definition('held-out-evaluation', ('Passé au test', 'Held-out test completed'),
        ('Des mesures sur des exemples réservés.', 'Measurements on held-out examples.'),
        ('Terminer un entraînement avec des pertes train, validation et test finies et au moins 100 exemples ou cibles réellement évalués dans le test.', 'Complete training with finite training, validation and test losses and at least 100 examples or targets actually evaluated in test.'), 'foundations'),
    _definition('digits-95', ('Ça généralise sur ces chiffres', 'Generalizing to these digits'),
        ('Un résultat mesuré sur les chiffres réservés.', 'A measured result on held-out digits.'),
        ('Sur les chiffres 8×8 intégrés, sans échantillons personnels, seed 42, normalisation unité, bruit 0 et fractions train/validation 0,7/0,15 : terminer avec au moins 95 % d’exactitude sur au moins 200 exemples de test.', 'On bundled 8×8 digits, with no personal samples, seed 42, unit normalization, noise 0 and training/validation fractions 0.7/0.15: complete training with at least 95% accuracy on at least 200 test examples.'), 'mastery'),
    _definition('mnist-95', ('MNIST : passage au test', 'MNIST: the held-out test'),
        ('Un résultat mesuré sur les 10 000 chiffres du test officiel.', 'A measured result on the 10,000 digits in the official test.'),
        ('Sur MNIST officiel, sans exemples personnels, seed 42, normalisation unité, bruit 0 et fractions entraînement/validation 0,9/0,1 : terminer avec au moins 95 % d’exactitude sur les 10 000 images du test officiel. L’artefact de données doit attester les groupes 54 000/6 000/10 000 et correspondre à l’empreinte des données évaluées.', 'On official MNIST, with no personal examples, seed 42, unit normalization, noise 0 and training/validation fractions 0.9/0.1: complete training with at least 95% accuracy on the 10,000 official test images. The data artifact must record the 54,000/6,000/10,000 splits and match the evaluated data fingerprint.'), 'mastery'),
    _definition('documented-corpus', ('Cuisine personnelle', 'Your own recipe'),
        ('Un corpus personnel documenté et contrôlé.', 'A documented, checked personal corpus.'),
        ('Terminer un entraînement custom_text avec source, langue et licence explicitement renseignées pour chaque document conservé, trois splits non vides et une analyse après préparation sans doublon exact ou normalisé entre splits.', 'Complete custom_text training with explicit source, language and license for every retained document, three nonempty splits and a post-preparation analysis reporting no exact or normalized duplicates across splits.'), 'exploration'),
    _definition('bpe-builder', ('Forger son vocabulaire', 'Forge your vocabulary'),
        ('Des fusions BPE réellement apprises.', 'Actually learned BPE merges.'),
        ('Terminer un entraînement avec un tokenizer BPE possédant au moins une fusion et un artefact de données attestant son apprentissage sur le train seul.', 'Complete training with a BPE tokenizer containing at least one merge and a data artifact recording fitting on training data only.'), 'mastery'),
    _definition('beyond-chapter', ('Hors programme', 'Beyond the lesson'),
        ('Un mécanisme utilisé avant son chapitre conseillé.', 'A mechanism used before its recommended chapter.'),
        ('Terminer un entraînement avec une brique introduite plus tard : embedding avant 6, attention avant 8, têtes/positions avant 9, normalisation/résidu avant 10, RMSNorm/SiLU/produit avant 15, RoPE avant 16 ou RepeatKV avant 17.', 'Complete training with a brick introduced later: embedding before 6, attention before 8, heads/positions before 9, normalization/residual before 10, RMSNorm/SiLU/product before 15, RoPE before 16 or RepeatKV before 17.'), 'exploration'),
    _definition('attention-calendar', ('Changer de champ de vision', 'Change the field of view'),
        ('Un calendrier d’attention construit et entraîné.', 'A constructed and trained attention schedule.'),
        ('Terminer un entraînement avec au moins deux masques causaux ayant des paramètres fenêtre/bloc différents.', 'Complete training with at least two causal masks having different window/block settings.'), 'exploration'),
    _definition('shared-kv', ('Partager sans confondre', 'Share without confusing'),
        ('Des projections K/V partagées entre plusieurs têtes Q.', 'K/V projections shared across multiple Q heads.'),
        ('Terminer un entraînement dont le graphe compilé relie K et V, répétés par le même facteur supérieur à 1, aux scores et au mélange d’une attention à plusieurs têtes Q.', 'Complete training whose compiled graph connects K and V, repeated by the same factor above 1, to the scores and mixing of attention with multiple Q heads.'), 'mastery'),
    _definition('cache-verified', ('Le cache fait son travail', 'The cache does its job'),
        ('Un cache réellement utilisé et comparé à sa référence.', 'An actually used cache compared with its reference.'),
        ('Sauvegarder un profil float32 sans quantification, même périphérique et protocole compact pour référence/variante, avec cache non vide, au moins deux étapes decode, au moins trois logits comparés sur toute la trajectoire, tokens identiques et écart maximal des logits ≤ 0,00001.', 'Save a float32 unquantized profile with the same device and compact protocol for reference/variant, nonempty cache, at least two decode calls, at least three logit steps covering the entire trajectory, identical tokens and maximum logit difference ≤ 0.00001.'), 'mastery'),
    _definition('half-size', ('Moitié moins, presque autant', 'Half as big, almost as capable'),
        ('Un compromis taille/validation observé.', 'An observed size/validation tradeoff.'),
        ('Enregistrer une comparaison à données, protocole, seed, précision et budgets consommés identiques : un modèle possède au plus la moitié des paramètres de l’autre et sa perte de validation reste au plus 5 % plus élevée.', 'Record a comparison with identical data, protocol, seed, precision and consumed budgets: one model has at most half the parameters of the other and its validation loss is no more than 5% higher.'), 'mastery'),
    _definition('one-factor', ('Une vraie ablation', 'A controlled ablation'),
        ('Un seul champ modifié, avec les conditions conservées.', 'A single field changed while retaining conditions.'),
        ('Enregistrer une comparaison avec les mêmes données, protocole, seed, précision et budgets consommés, et exactement un champ de configuration calculatoire différent, hors position des briques.', 'Record a comparison with the same data, protocol, seed, precision and consumed budgets, and exactly one changed computation configuration field, excluding canvas positions.'), 'mastery'),
    _definition('three-seeds', ('Pas un coup de chance', 'Not just one lucky seed'),
        ('Trois répétitions conservées, avec les mêmes conditions.', 'Three retained repeats with the same conditions.'),
        ('Terminer trois entraînements avec trois seeds distinctes, même graphe, réglages hors seed, données effectivement découpées, tokenizer, protocole et budgets consommés identiques ; conserver leurs mesures de validation.', 'Complete three training runs with three distinct seeds and identical graph, non-seed settings, actual data splits, tokenizer, protocol and consumed budgets; retain their validation measurements.'), 'mastery'),
    _definition('oom-recovery', ('Cette fois, ça rentre', 'It fits this time'),
        ('Revenir à une expérience utilisable après un OOM.', 'Return to a usable experiment after an OOM.'),
        ('Après une erreur out_of_memory, modifier le graphe ou les réglages d’entraînement du même projet et terminer une nouvelle tentative avec au moins une mise à jour.', 'After an out_of_memory error, change the graph or training settings in the same project and complete a new attempt with at least one update.'), 'exploration'),
    _definition('resume-exact', ('Reprise à l’identique', 'An identical resume'),
        ('Une reprise comparée indépendamment à une exécution continue.', 'A resume independently compared with a continuous run.'),
        ('Sauvegarder une vérification resume_equivalence réussie comparant une tentative reprise et une tentative continue : poids, état optimiseur, progression et générateurs aléatoires identiques, avec conditions compatibles.', 'Save a passed resume_equivalence verification comparing resumed and continuous attempts: identical weights, optimizer state, progress and random generators under compatible conditions.'), 'mastery'),
    _definition('s-a7f3c9', ('Ça rentrait dans ma tête', 'It fitted in my head'),
        ('Des millions d’idées pour quelques pixels.', 'A million ideas for a few pixels.'),
        ('Faire valider un graphe d’au moins un million de paramètres aux chapitres 1 à 4. Le lancement d’un entraînement réussi n’est pas requis.', 'Have a graph with at least one million parameters validated in chapters 1–4. Successful training is not required.'), 'laboratory', True),
    _definition('s-d2e8b1', ('CUDA OOM streak', 'CUDA OOM streak'),
        ('La VRAM a exprimé un avis très clair.', 'The VRAM expressed a very clear opinion.'),
        ('Obtenir trois tentatives terminales consécutives du même projet demandées sur CUDA, chacune avec une erreur out_of_memory mentionnant explicitement CUDA. Une autre fin de tentative interrompt la série.', 'Obtain three consecutive terminal attempts in the same project requested on CUDA, each with an out_of_memory error explicitly mentioning CUDA. Any other terminal outcome breaks the streak.'), 'laboratory', True),
    _definition('s-f4c6a0', ('Vers l’infini et au-delà', 'To infinity and beyond'),
        ('Le laboratoire a rencontré une valeur non finie.', 'The laboratory encountered a nonfinite value.'),
        ('Conserver une tentative avec un événement nonfinite de perte, gradients, norme ou poids, ou une erreur structurée nonfinite. Une grande perte finie ne compte pas.', 'Retain an attempt with a nonfinite loss, gradient, norm or weight event, or a structured nonfinite error. A large finite loss does not count.'), 'laboratory', True),
]


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(value):
    return _number(value) and value > 0


def _integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _request(run):
    return _dict(run.get('request'))


def _result(run):
    return _dict(run.get('result'))


def _events(run, type=None):
    return [event for event in _list(run.get('events')) if isinstance(event, dict) and (type is None or event.get('type') == type)]


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return stamp.timestamp() if stamp.tzinfo is not None else None
    except (ValueError, OverflowError, OSError):
        return None


def _timestamp(run):
    return _time(run.get('created_at'))


def _finished_time(run):
    value = _time(run.get('finished_at'))
    if value is not None:
        return value
    terminal = [_time(event.get('recorded_at')) for event in _events(run, 'status')
                if event.get('status') in {'completed', 'stopped', 'error', 'interrupted'}]
    return max((stamp for stamp in terminal if stamp is not None), default=None)


def _metric(run, split):
    return _dict(_dict(_result(run).get('evaluation')).get(split))


def _loss(run, split):
    value = _metric(run, split).get('loss')
    return value if _number(value) and value >= 0 else None


def _successful(run):
    metric = _metric(run, 'train')
    return run.get('status') == 'completed' and _integer(_result(run).get('step'), 1) and _loss(run, 'train') is not None and _positive(metric.get('count'))


def _trained(run):
    # Finished/stopped models can be used, but an initialization-only checkpoint
    # does not prove that the learner has trained the model.
    return run.get('status') in {'completed', 'stopped'} and _integer(_result(run).get('step'), 1)


def _graph(run):
    return _dict(_request(run).get('graph'))


def _nodes(run):
    return [node for node in _list(_graph(run).get('nodes')) if isinstance(node, dict)]


def _canonical_graph(graph):
    graph = _dict(graph)
    nodes = [{key: value for key, value in node.items() if key != 'position'} for node in _list(graph.get('nodes')) if isinstance(node, dict)]
    edges = [edge for edge in _list(graph.get('edges')) if isinstance(edge, dict)]
    return dict(nodes=sorted(nodes, key=lambda node: str(node.get('id', ''))), edges=sorted(edges, key=lambda edge: json.dumps(edge, sort_keys=True)))


_PARAMETERS = {'input': {'features'}, 'tokens': {'context_length'}, 'one_hot': {'vocab_size'},
               'embedding': {'vocab_size', 'embedding_dim'}, 'linear': {'in_features', 'out_features', 'bias'},
               'activation': {'name'}, 'dropout': {'p'}, 'layer_norm': {'features', 'eps'},
               'rms_norm': {'features', 'eps'}, 'split_heads': {'heads'}, 'rope': {'rotary_dim', 'base'},
               'repeat_kv': {'repeats'}, 'causal_mask': {'window_size', 'block_size'}}


def _computed_graph(run):
    compiled = {}
    for event in _events(run, 'graph'):
        for operation in _list(event.get('operations')) + _list(event.get('layers')):
            if isinstance(operation, dict) and isinstance(operation.get('id'), str):
                compiled[operation['id']] = operation
    nodes = []
    by_id = {}
    for node in _nodes(run):
        kind = node.get('kind')
        operation = compiled.get(node.get('id'), {})
        if operation.get('kind') == kind:
            source = _dict(operation.get('params')) if 'params' in operation else operation
        else:
            source = _dict(node.get('params'))
        params = {key: value for key, value in source.items() if key in _PARAMETERS.get(kind, set())}
        # These explicit defaults are part of the current runtime contract;
        # compiled operations provide shape-dependent defaults such as RoPE's
        # rotary_dim, rather than trying to infer those from canvas positions.
        if kind == 'linear':
            params.setdefault('bias', True)
        elif kind in {'layer_norm', 'rms_norm'}:
            params.setdefault('eps', 1e-6 if kind == 'rms_norm' else 1e-5)
        elif kind == 'rope':
            params.setdefault('base', 10000)
        nodes.append(dict(id=node.get('id'), kind=kind, params=params))
        by_id[node.get('id')] = kind
    edges = []
    for edge in _list(_graph(run).get('edges')):
        if not isinstance(edge, dict):
            continue
        kind = by_id.get(edge.get('target'))
        handle = edge.get('targetHandle')
        if kind not in {'add', 'multiply', 'attention_scores', 'attention_mix'} and handle in {None, '', 'input', 'x', 'in'}:
            handle = 'input'
        edges.append(dict(source=edge.get('source'), target=edge.get('target'), targetHandle=handle))
    return dict(nodes=sorted(nodes, key=lambda node: str(node.get('id', ''))), edges=sorted(edges, key=lambda edge: json.dumps(edge, sort_keys=True)))


def _computed_training(run):
    raw = _dict(_request(run).get('training'))
    result = {key: raw[key] for key in ('epochs', 'batch_size', 'seed', 'optimizer', 'learning_rate', 'weight_decay', 'device') if key in raw}
    if _family(run) == 'language':
        defaults = dict(initialization='default', gradient_clip=None, accumulation_steps=1,
                        max_steps=None, max_tokens=None, lr_schedule='constant', warmup_steps=0,
                        min_lr_ratio=0, precision='float32')
        result.update({key: raw.get(key, default) for key, default in defaults.items()})
        result['betas'] = raw.get('betas', [.9, .999]) if raw.get('optimizer') in {'adam', 'adamw'} else None
        if result['lr_schedule'] == 'constant':
            result['min_lr_ratio'] = 0
    return result


def _config(run):
    request = _request(run)
    return dict(graph=_computed_graph(run), task=_dict(request.get('task')), training=_computed_training(run))


def _changes(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [item for key in sorted(set(a) | set(b)) for item in _changes(a.get(key), b.get(key), f'{path}.{key}' if path else key)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [item for index, (aa, bb) in enumerate(zip(a, b)) for item in _changes(aa, bb, f'{path}.{index}')]
    return [] if a == b else [path]


def _family(run):
    return run.get('family')


def _same_data(a, b):
    if _family(a) not in {'language', 'classification'} or _family(a) != _family(b):
        return False
    ra, rb = _result(a), _result(b)
    fields = ['dataset_fingerprint']
    if _family(a) == 'language':
        fields += ['tokenizer_fingerprint', 'source_fingerprint', 'output_mode', 'protocol', 'metric_definition']
    elif not a.get('metric_definition') or a.get('metric_definition') != b.get('metric_definition'):
        return False
    return all(isinstance(ra.get(key), str) and bool(ra[key]) and ra.get(key) == rb.get(key) for key in fields)


def _same_budget(a, b):
    ra, rb = _result(a), _result(b)
    fields = ('step', 'tokens', 'microbatches') if _family(a) == 'language' else ('step', 'epoch')
    if not all(_integer(ra.get(key), 1) and ra.get(key) == rb.get(key) for key in fields):
        return False
    if _family(a) == 'classification':
        ta, tb = _dict(_request(a).get('training')), _dict(_request(b).get('training'))
        return _integer(ta.get('batch_size'), 1) and ta.get('batch_size') == tb.get('batch_size') and _positive(_metric(a, 'train').get('count')) and _metric(a, 'train').get('count') == _metric(b, 'train').get('count')
    return True


def _controlled_pair(a, b):
    ta, tb = _dict(_request(a).get('training')), _dict(_request(b).get('training'))
    return _successful(a) and _successful(b) and _same_data(a, b) and _same_budget(a, b) and _integer(ta.get('seed')) and ta.get('seed') == tb.get('seed') and ta.get('precision', 'float32') == tb.get('precision', 'float32')


def _calculation_field(path, run):
    """An ignored extra request key is not a computational ablation."""
    if path.startswith('training.'):
        fields = {'optimizer', 'learning_rate', 'weight_decay', 'device'}
        if _family(run) == 'language':
            fields |= {'initialization', 'gradient_clip', 'lr_schedule', 'warmup_steps', 'betas.0', 'betas.1'}
            if _dict(_request(run).get('training')).get('lr_schedule') in {'linear', 'cosine'}:
                fields.add('min_lr_ratio')
        return path[9:] in fields
    match = re.fullmatch(r'graph\.nodes\.(\d+)\.(kind|params\.([a-z_]+))', path)
    if match:
        nodes = _canonical_graph(_graph(run))['nodes']
        index = int(match[1])
        if index >= len(nodes):
            return False
        if match[2] == 'kind':
            return True
        return match[3] in _PARAMETERS.get(nodes[index].get('kind'), set())
    return re.fullmatch(r'graph\.edges\.\d+\.(source|target|targetHandle)', path) is not None


def _oom(run, cuda=False):
    error = _dict(run.get('error'))
    if run.get('status') != 'error' or error.get('code') != 'out_of_memory':
        return False
    if not cuda:
        return True
    training = _dict(_request(run).get('training'))
    message = error.get('message')
    return training.get('device') == 'cuda' and isinstance(message, str) and re.search(r'\bcuda\b', message, re.I) is not None and re.search(r'out\s+of\s+memory', message, re.I) is not None


def _cache_proof(profile):
    baseline = _dict(profile.get('baseline'))
    original = _dict(baseline.get('options'))
    ids = baseline.get('generated_ids')
    if not isinstance(ids, list) or len(ids) < 3 or not all(_integer(id) for id in ids):
        return None
    if original.get('precision') != 'float32' or original.get('quantization') != 'none' or original.get('use_cache') is not False or original.get('padding_protocol') != 'compact_causal' or original.get('device') not in {'cpu', 'cuda'}:
        return None
    for index, scenario in enumerate(_list(profile.get('scenarios'))):
        if not isinstance(scenario, dict) or scenario.get('error'):
            continue
        options = _dict(scenario.get('options'))
        cache = _dict(_dict(scenario.get('runtime')).get('cache'))
        if options.get('precision') != 'float32' or options.get('quantization') != 'none' or options.get('device') != original.get('device') or options.get('padding_protocol') != 'compact_causal' or options.get('use_cache') is not True:
            continue
        if not _positive(cache.get('actual_bytes')) or not _integer(cache.get('decode_calls'), 2):
            continue
        difference = scenario.get('logit_max_abs_difference')
        if scenario.get('generated_ids') != ids or scenario.get('decoded_token_match') is not True or scenario.get('compared_logit_steps') != len(ids) or scenario.get('compared_tokens') != len(ids):
            continue
        if _number(difference) and 0 <= difference <= 1e-5:
            return dict(scenario_index=index, compared_steps=len(ids), maximum_logit_difference=difference,
                        cache_bytes=cache['actual_bytes'], decode_calls=cache['decode_calls'], device=original['device'])
    return None


def _shared_kv_proof(operations):
    """Recognize connected K and V sharing, not an unrelated RepeatKV node."""
    by_id = {op.get('id'): op for op in operations if isinstance(op.get('id'), str)}

    def follow(source, kinds):
        visited = set()
        while isinstance(source, str) and source not in visited:
            visited.add(source)
            op = by_id.get(source, {})
            if op.get('kind') not in kinds:
                return op
            source = _dict(op.get('inputs')).get('input')
        return {}

    for mix in operations:
        if mix.get('kind') != 'attention_mix':
            continue
        inputs = _dict(mix.get('inputs'))
        scores = follow(inputs.get('weights'), {'softmax', 'causal_mask'})
        if scores.get('kind') != 'attention_scores':
            continue
        k = follow(_dict(scores.get('inputs')).get('k'), {'rope'})
        v = follow(inputs.get('v'), set())
        q = by_id.get(_dict(scores.get('inputs')).get('q'), {})
        if k.get('kind') != 'repeat_kv' or v.get('kind') != 'repeat_kv':
            continue
        repeat = _dict(k.get('params')).get('repeats')
        if not _integer(repeat, 2) or _dict(v.get('params')).get('repeats') != repeat:
            continue
        shapes = [op.get('shape') for op in (k, v, q)]
        if all(isinstance(shape, list) and len(shape) == 4 and _integer(shape[1], 2) for shape in shapes) and shapes[0][1] == shapes[1][1] == shapes[2][1]:
            return dict(repeats=repeat, query_heads=shapes[0][1])
    return None


def evaluate_achievements(runs, artifact_loader):
    """Return rule definitions, progress and candidate receipts without mutation.

    Creation timestamps establish per-run discovery order; terminal timestamps
    establish streaks. Missing finish times cannot prove chronological streaks.
    ``artifact_loader(run_id, relative_path)`` returns a dict or None and must
    resolve paths inside that run. Browser flags are never inputs to these rules.
    """
    source = [run for run in runs if isinstance(run, dict) and isinstance(run.get('id'), str)]
    ordered = [run for _, run in sorted(enumerate(source), key=lambda row: (_timestamp(row[1]) if _timestamp(row[1]) is not None else float('-inf'), row[0]))]
    registry = {run['id']: run for run in ordered}
    uncertain_projects = {run.get('project_id') for run in ordered if isinstance(run.get('project_id'), str)
                          and run.get('status') in {'completed', 'stopped', 'error', 'interrupted'} and _finished_time(run) is None}
    candidates, progress, loaded = {}, {}, {}

    def advance(id, current, target=1, unit='runs'):
        if not _number(current) or not _positive(target):
            return
        current = max(0, min(current, target))
        previous = progress.get(id)
        if previous is None or current / target > previous['current'] / previous['target']:
            progress[id] = dict(current=current, target=target, unit=unit)

    def award(id, records, evidence=None, refs=None):
        if id in candidates:
            return
        ids = list(dict.fromkeys(run['id'] for run in records))
        candidates[id] = dict(achievement_id=id, rule_version=RULE_VERSION, run_ids=ids,
                              evidence=dict(run_ids=ids, **(evidence or {})), artifact_refs=refs or [])

    def artifact(run, event):
        name = event.get('artifact')
        if not isinstance(name, str) or not name:
            return None
        key = (run['id'], name)
        if key not in loaded:
            try:
                value = artifact_loader(*key)
            except (OSError, ValueError, KeyError, TypeError):
                value = None
            loaded[key] = value if isinstance(value, dict) else None
        return loaded[key]

    def ref(run, event):
        return dict(run_id=run['id'], artifact=event['artifact'])

    # Initialize visible progress deterministically. Secret progress is private.
    for definition in DEFINITIONS:
        advance(definition['id'], 0)
    for id, target, unit in [('held-out-evaluation', 100, 'evaluation_items'), ('digits-95', 95, 'accuracy_percent'), ('mnist-95', 95, 'accuracy_percent'), ('documented-corpus', 3, 'splits'), ('bpe-builder', 1, 'merges'), ('attention-calendar', 2, 'masks'), ('cache-verified', 3, 'compared_steps'), ('three-seeds', 3, 'seeds'), ('s-d2e8b1', 3, 'runs')]:
        progress[id] = dict(current=0, target=target, unit=unit)

    seed_groups = {}
    introduced = {'embedding': 6, 'attention_scores': 8, 'attention_mix': 8, 'causal_mask': 8,
                  'split_heads': 9, 'merge_heads': 9, 'positions': 9, 'layer_norm': 10, 'add': 10,
                  'rms_norm': 15, 'multiply': 15, 'rope': 16, 'repeat_kv': 17}

    for run in ordered:
        result, request = _result(run), _request(run)
        successful = _successful(run)
        compiled = _events(run, 'graph')
        count = next((event.get('parameter_count') for event in compiled if _integer(event.get('parameter_count'), 1)), None)
        if str(run.get('chapter_id')) in {'01', '02', '03', '04'} and _integer(count, 1_000_000):
            award('s-a7f3c9', [run], dict(parameter_count=count, chapter_id=run['chapter_id']))
        nonfinite = next((event for event in _events(run, 'nonfinite') if event.get('stage') in {'loss', 'gradients', 'gradient_norm', 'weights', 'optimizer'}), None)
        if nonfinite is not None or _dict(run.get('error')).get('code') == 'nonfinite':
            award('s-f4c6a0', [run], dict(stage=nonfinite.get('stage') if nonfinite is not None else 'reported_error'))

        if successful:
            award('first-training', [run], dict(step=result['step'], train_loss=_loss(run, 'train'), train_count=_metric(run, 'train')['count']))
            test, validation = _metric(run, 'test'), _metric(run, 'validation')
            if _loss(run, 'validation') is not None and _loss(run, 'test') is not None and _positive(validation.get('count')):
                advance('held-out-evaluation', test.get('count'), 100, 'evaluation_items')
                if _number(test.get('count')) and test['count'] >= 100:
                    award('held-out-evaluation', [run], dict(test_count=test['count'], validation_count=validation['count'], test_loss=_loss(run, 'test')))
            task, training = _dict(request.get('task')), _dict(request.get('training'))
            personal = task.get('personal_samples', [])
            digits_protocol = _family(run) == 'classification' and _same_data(run, run) and task.get('dataset') == 'digits' and isinstance(personal, list) and not personal and task.get('normalization') == 'unit' and _number(task.get('noise')) and task['noise'] == 0 and task.get('train_fraction') == .7 and task.get('validation_fraction') == .15 and training.get('seed') == 42
            accuracy = test.get('accuracy')
            if digits_protocol and _number(accuracy) and 0 <= accuracy <= 1 and _number(test.get('count')) and test['count'] >= 200:
                advance('digits-95', accuracy * 100, 95, 'accuracy_percent')
                if accuracy >= .95:
                    award('digits-95', [run], dict(test_accuracy=accuracy, test_count=test['count'], challenge_protocol='bundled-digits-seed42-unit-noise0-splits70-15-v1'))
            mnist_protocol = (_family(run) == 'classification' and _same_data(run, run)
                and task.get('dataset') == 'mnist' and not task.get('only_personal', False)
                and isinstance(personal, list) and not personal and task.get('normalization') == 'unit'
                and _number(task.get('noise')) and task['noise'] == 0
                and task.get('train_fraction') == .9 and task.get('validation_fraction') == .1
                and _integer(training.get('seed')) and training['seed'] == 42
                and _loss(run, 'validation') is not None and _loss(run, 'test') is not None)
            if mnist_protocol and _number(accuracy) and 0 <= accuracy <= 1 and test.get('count') == 10000:
                for event in _events(run, 'dataset'):
                    if event.get('artifact') != 'dataset.json':
                        continue
                    data = _dict(artifact(run, event))
                    splits = dict(train=54000, validation=6000, test=10000)
                    verified = (data.get('dataset') == 'mnist'
                        and data.get('protocol') == 'official_test_held_out_stratified_training_validation_v1'
                        and data.get('official_splits') == dict(train=60000, test=10000)
                        and data.get('splits') == splits
                        and data.get('fingerprint') == result.get('dataset_fingerprint')
                        and all(_metric(run, split).get('count') == count for split, count in splits.items()))
                    if verified:
                        advance('mnist-95', accuracy*100, 95, 'accuracy_percent')
                        if accuracy >= .95:
                            award('mnist-95', [run], dict(test_accuracy=accuracy, test_count=10000,
                                dataset_fingerprint=result['dataset_fingerprint'], splits=splits,
                                official_splits=data['official_splits'],
                                challenge_protocol='official-mnist-seed42-unit-noise0-train90-val10-test10000-v1'),
                                refs=[ref(run, event)])
                        break
            resumed = next((event for event in _events(run, 'resumed') if _integer(event.get('step')) and result['step'] > event['step']), None)
            if request.get('resume_run_id') in registry and resumed is not None:
                award('resumed-run', [registry[request['resume_run_id']], run], dict(resumed_step=resumed['step'], final_step=result['step']))
            chapter = run.get('chapter_id')
            try:
                number = int(chapter)
            except (ValueError, TypeError):
                number = 0
            beyond = sorted({node.get('kind') for node in _nodes(run) if isinstance(node.get('kind'), str) and number > 0 and number < introduced.get(node['kind'], 0)})
            if any(node.get('kind') == 'activation' and _dict(node.get('params')).get('name') == 'silu' for node in _nodes(run)) and 0 < number < 15:
                beyond.append('silu')
            if beyond:
                award('beyond-chapter', [run], dict(chapter_id=chapter, mechanisms=beyond))
            masks = {json.dumps({key: value for key, value in _dict(node.get('params')).items() if key in {'window_size', 'block_size'}}, sort_keys=True) for node in _nodes(run) if node.get('kind') == 'causal_mask'}
            advance('attention-calendar', len(masks), 2, 'masks')
            if len(masks) >= 2:
                award('attention-calendar', [run], dict(distinct_mask_settings=len(masks)))
            operations = [op for event in compiled for op in _list(event.get('operations')) if isinstance(op, dict)]
            sharing = _shared_kv_proof(operations)
            if sharing:
                award('shared-kv', [run], sharing)

            for event in _events(run, 'dataset'):
                data = artifact(run, event)
                if data is None:
                    continue
                tokenizer = _dict(result.get('tokenizer')) or _dict(data.get('tokenizer_state'))
                merges = _list(tokenizer.get('merges'))
                if tokenizer.get('type') == 'bpe' and data.get('tokenizer_fit_split') == 'train':
                    advance('bpe-builder', len(merges), 1, 'merges')
                    if merges:
                        award('bpe-builder', [run], dict(merge_count=len(merges)), [ref(run, event)])
                manifest = [row for row in _list(data.get('source_manifest')) if isinstance(row, dict)]
                analysis = _dict(_dict(data.get('preparation_report')).get('after_preparation'))
                duplicates = _dict(analysis.get('cross_split_duplicates'))
                rows = _list(task.get('documents'))
                retained = [row for row in manifest if _integer(row.get('document_id')) and row['document_id'] < len(rows)]
                declared = all(isinstance(rows[row['document_id']], dict) and all(isinstance(rows[row['document_id']].get(key), str) and bool(rows[row['document_id']][key].strip()) for key in ('source', 'language', 'license')) for row in retained)
                known = all(row.get('language') not in {None, '', 'und'} and row.get('license') not in {None, '', 'unspecified'} and bool(row.get('source')) for row in retained)
                splits = {row.get('split') for row in retained}
                clean = duplicates.get('exact') == [] and duplicates.get('normalized') == []
                if task.get('dataset') == 'custom_text' and manifest and len(retained) == len(manifest) and declared and known and clean and analysis.get('document_count') == len(manifest):
                    advance('documented-corpus', len(splits & {'train', 'validation', 'test'}), 3, 'splits')
                    if splits == {'train', 'validation', 'test'}:
                        award('documented-corpus', [run], dict(retained_documents=len(manifest), checked_splits=['train', 'validation', 'test'], cross_split_exact_duplicates=0, cross_split_normalized_duplicates=0), [ref(run, event)])

            if _same_data(run, run) and _same_budget(run, run) and _loss(run, 'validation') is not None and _positive(validation.get('count')) and _integer(training.get('seed')):
                config = _config(run)
                config['training'] = {key: value for key, value in config['training'].items() if key != 'seed'}
                signature = dict(config=config, data={key: result.get(key) for key in ('dataset_fingerprint', 'tokenizer_fingerprint', 'source_fingerprint', 'output_mode', 'protocol', 'metric_definition')}, budget={key: result.get(key) for key in ('step', 'tokens', 'microbatches', 'epoch')})
                key = hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()
                group = seed_groups.setdefault(key, {})
                group.setdefault(training['seed'], run)
                advance('three-seeds', len(group), 3, 'seeds')
                if len(group) >= 3:
                    records = list(group.values())[:3]
                    award('three-seeds', records, dict(seeds=list(group)[:3], validation_losses=[_loss(record, 'validation') for record in records]))

        for event in _events(run):
            if event.get('type') not in {'inference', 'profile', 'comparison', 'verification'}:
                continue
            data = artifact(run, event)
            if data is None:
                continue
            refs = [ref(run, event)]
            if event.get('type') == 'inference' and _trained(run):
                if event.get('mode') == 'generate' and _family(run) == 'language' and _list(data.get('generated_ids')) and all(_integer(id) for id in data['generated_ids']) and _list(data.get('steps')):
                    steps = data['steps']
                    if len(steps) == len(data['generated_ids']) and all(isinstance(step, dict) and step.get('token_id') == id and _number(step.get('probability')) and 0 <= step['probability'] <= 1 for step, id in zip(steps, data['generated_ids'])):
                        award('used-language-model', [run], dict(generated_tokens=len(data['generated_ids'])), refs)
                elif event.get('mode') == 'predict' and _family(run) == 'classification':
                    predictions = data.get('predictions')
                    probabilities = [prediction.get('probabilities') for prediction in predictions if isinstance(prediction, dict)] if isinstance(predictions, list) else data.get('probabilities')
                    if isinstance(probabilities, list) and probabilities and all(isinstance(row, list) and row and all(_number(value) and 0 <= value <= 1 for value in row) and abs(sum(row)-1) <= 1e-4 for row in probabilities):
                        award('used-model', [run], dict(predicted_examples=len(probabilities)), refs)
            elif event.get('type') == 'profile' and _trained(run):
                proof = _cache_proof(data)
                if proof is not None:
                    award('cache-verified', [run], proof, refs)
            elif event.get('type') == 'comparison':
                a, b = registry.get(data.get('run_a')), registry.get(data.get('run_b'))
                if not a or not b or a['id'] == b['id'] or not _successful(a) or not _successful(b) or not _same_data(a, b):
                    continue
                # The report is persisted by the API, not supplied by a client.
                if data.get('metrics_comparable', data.get('perplexity_comparable')) is not True:
                    continue
                award('compared-runs', [a, b], dict(evaluation_protocol='matching_known_data_and_protocol'), refs)
                if not _controlled_pair(a, b):
                    continue
                changed = _changes(_config(a), _config(b))
                if len(changed) == 1 and _calculation_field(changed[0], b):
                    # Paths are technical fields; raw personal documents and
                    # their changed values are never copied into receipts.
                    award('one-factor', [a, b], dict(changed_field=changed[0]), refs)
                ra, rb = _result(a), _result(b)
                if not _integer(ra.get('parameter_count'), 1) or not _integer(rb.get('parameter_count'), 1):
                    continue
                small, large = (a, b) if ra['parameter_count'] <= rb['parameter_count'] else (b, a)
                count_small, count_large = _result(small)['parameter_count'], _result(large)['parameter_count']
                loss_small, loss_large = _loss(small, 'validation'), _loss(large, 'validation')
                if count_small * 2 <= count_large and loss_small is not None and loss_large is not None and _positive(_metric(small, 'validation').get('count')) and _metric(small, 'validation').get('count') == _metric(large, 'validation').get('count') and loss_small <= loss_large * 1.05:
                    award('half-size', [small, large], dict(smaller_parameters=count_small, larger_parameters=count_large, smaller_validation_loss=loss_small, larger_validation_loss=loss_large, maximum_relative_loss_increase=.05), refs)
            elif event.get('type') == 'verification' and data.get('kind') == 'resume_equivalence' and data.get('passed') is True:
                a, b = registry.get(data.get('run_a')), registry.get(data.get('run_b'))
                checks = _dict(data.get('checks'))
                required = {'completed_attempts', 'continuous_reference', 'resumed_attempt', 'resume_lineage', 'model_state', 'optimizer_state', 'rng_state', 'cuda_rng_state', 'model_has_parameters'}
                verified = required.issubset(checks) and all(_dict(check).get('status') == 'equal' for check in checks.values()) and _integer(data.get('tensors_compared'), 1)
                if verified and a and b and a['id'] != b['id'] and _successful(a) and _successful(b) and _same_data(a, b) and _same_budget(a, b) and bool(_request(a).get('resume_run_id')) != bool(_request(b).get('resume_run_id')):
                    award('resume-exact', [a, b], dict(verification_kind='resume_equivalence', passed=True), refs)

    # Concurrent workers can finish in a different order than they were
    # launched. A success between two OOM completions breaks the streak even
    # when that successful job was created after all of the failing jobs.
    terminal = [run for run in ordered if run.get('status') in {'completed', 'stopped', 'error', 'interrupted'} and _finished_time(run) is not None]
    terminal.sort(key=_finished_time)
    project_ooms, cuda_series = {}, {}
    for run in terminal:
        project = run.get('project_id')
        if not isinstance(project, str) or not project:
            continue
        if _oom(run, cuda=True):
            sequence = cuda_series.setdefault(project, [])
            sequence.append(run)
            advance('s-d2e8b1', len(sequence), 3)
            if len(sequence) >= 3 and project not in uncertain_projects:
                award('s-d2e8b1', sequence[-3:], dict(consecutive_cuda_ooms=3, chronology='terminal_completion_times'))
        else:
            cuda_series[project] = []
        if _successful(run) and project in project_ooms:
            previous = project_ooms[project]
            # The replacement attempt must have started after the OOM, not
            # merely happened to finish later while already running.
            created = _timestamp(run)
            before, after = _config(previous), _config(run)
            changed = before['graph'] != after['graph'] or before['training'] != after['training']
            if created is not None and created >= _finished_time(previous) and changed:
                award('oom-recovery', [previous, run], dict(completed_step=_result(run)['step']))
        if _oom(run):
            project_ooms[project] = run

    # A won rule always exposes a completed progress bar with its original unit.
    for id in candidates:
        if id in progress:
            progress[id]['current'] = progress[id]['target']
        # Keep the conditions actually earned with the durable receipt. A
        # future catalogue revision must not silently reinterpret an old win.
        candidates[id]['definition'] = copy.deepcopy(next(item for item in DEFINITIONS if item['id'] == id))
        candidates[id]['progress'] = copy.deepcopy(progress[id])
    return dict(catalog_version=CATALOG_VERSION, definitions=copy.deepcopy(DEFINITIONS),
                progress=progress, candidates=list(candidates.values()))


def public_achievements(evaluation, receipts):
    """Serialize the catalogue without leaking locked secret rules or evidence."""
    receipt_list = list(receipts.values()) if isinstance(receipts, dict) else list(receipts)
    awards = {receipt.get('achievement_id'): receipt for receipt in receipt_list if isinstance(receipt, dict)}
    result = []
    for definition in evaluation.get('definitions', DEFINITIONS):
        id = definition['id']
        receipt = awards.get(id)
        if definition['secret'] and receipt is None:
            result.append(dict(id=id, secret=True, unlocked=False))
            continue
        earned_definition = _dict(receipt.get('definition')) if receipt is not None else {}
        shown_definition = earned_definition if earned_definition.get('id') == id and earned_definition.get('rule_version') == receipt.get('rule_version') else definition
        shown_progress = receipt.get('progress') if receipt is not None and isinstance(receipt.get('progress'), dict) else evaluation.get('progress', {}).get(id, dict(current=0, target=1, unit='runs'))
        item = {**copy.deepcopy(shown_definition), 'unlocked': receipt is not None,
                'progress': copy.deepcopy(shown_progress)}
        if receipt is not None:
            item['award'] = {**copy.deepcopy(receipt), 'notification_pending': not bool(receipt.get('acknowledged_at'))}
            item['progress']['current'] = item['progress']['target']
        result.append(item)
    return result
