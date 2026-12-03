"""Task-family identifiers shared by the API and disposable workers."""

POST_TRAINING_STAGES = frozenset({'sft', 'lora', 'qlora', 'dpo', 'grpo', 'distillation'})
POST_TRAINING_DATASETS = frozenset({'conversations', 'preferences', 'arithmetic'})
LANGUAGE_DATASETS = frozenset({'names', 'sentences', 'custom_text'}) | POST_TRAINING_DATASETS
CLASSIFICATION_METRICS = 'classification_cross_entropy_accuracy_v1'
LANGUAGE_METRICS = 'language_cross_entropy_v1'


def is_language_task(task):
    return isinstance(task, dict) and isinstance(task.get('dataset'), str) and task['dataset'] in LANGUAGE_DATASETS
