import type { EducationProject } from '../services/education'
import { imageAugmentationIssue } from './image-augmentation'

export type NumericSettingField = 'dataset' | 'normalization' | 'noise' | 'augmentation' | 'train_fraction' | 'validation_fraction' | 'seed' | 'epochs' | 'batch_size' | 'learning_rate' | 'weight_decay' | 'optimizer' | 'device'
export interface NumericSettingIssue {
  field: NumericSettingField
  message: { fr: string; en: string }
}

const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const integer = (value: unknown, minimum: number): value is number => finite(value) && Number.isSafeInteger(value) && value >= minimum
const nonnegative = (value: unknown): value is number => finite(value) && value >= 0

/** Report settings to complete without altering the learner's draft or graph. */
export function numericSettingsIssues(project: EducationProject, scope: 'data' | 'training'): NumericSettingIssue[] {
  const issues: NumericSettingIssue[] = []
  const issue = (field: NumericSettingField, fr: string, en: string) => issues.push({ field, message: { fr, en } })
  const task = project.task
  const training = project.training
  if (!['digits','circles','mnist','fashion_mnist'].includes(String(task.dataset))) issue('dataset', 'Choisir un jeu de données.', 'Choose a dataset.')
  if (task.normalization !== 'unit' && task.normalization !== 'none') issue('normalization', 'Choisir une normalisation.', 'Choose a normalization.')
  if (!nonnegative(task.noise)) issue('noise', 'Saisir un bruit positif ou nul.', 'Enter a noise level greater than or equal to zero.')
  const augmentationIssue=imageAugmentationIssue(task.dataset,task.augmentation)
  if (augmentationIssue) issues.push({field:'augmentation',message:augmentationIssue})
  const mnist = ['mnist','fashion_mnist'].includes(String(task.dataset))
  const trainValid = finite(task.train_fraction) && task.train_fraction > 0 && (mnist?task.train_fraction<=1:task.train_fraction<1)
  const validationValid = finite(task.validation_fraction) && task.validation_fraction >= 0 && task.validation_fraction < 1
  if (!trainValid) issue('train_fraction', mnist?'Saisir une fraction d’entraînement supérieure à 0 et inférieure ou égale à 1.':'Saisir une fraction d’entraînement strictement entre 0 et 1.', mnist?'Enter a training fraction greater than 0 and at most 1.':'Enter a training fraction strictly between 0 and 1.')
  if (!validationValid) issue('validation_fraction', 'Saisir une fraction de validation comprise entre 0 inclus et 1 exclu.', 'Enter a validation fraction from 0 inclusive to 1 exclusive.')
  else if (trainValid && ['mnist','fashion_mnist'].includes(String(task.dataset)) && Math.abs((task.train_fraction as number)+(task.validation_fraction as number)-1)>1e-8) issue('validation_fraction', 'Les fractions d’entraînement et de validation doivent totaliser 1. Le test officiel est séparé.', 'Training and validation fractions must add up to 1. The official test set is separate.')
  else if (trainValid && !['mnist','fashion_mnist'].includes(String(task.dataset)) && (task.train_fraction as number) + (task.validation_fraction as number) >= 1) issue('validation_fraction', 'Réduire les fractions d’entraînement et de validation pour réserver une part au test.', 'Reduce the training and validation fractions to leave a share for testing.')
  if (!integer(training.seed, 0)) issue('seed', 'Saisir une graine aléatoire entière positive ou nulle.', 'Enter a random seed that is an integer greater than or equal to zero.')
  if (scope === 'training') {
    if (!integer(training.epochs, 1)) issue('epochs', 'Saisir un nombre entier d’époques supérieur ou égal à 1.', 'Enter an integer number of epochs greater than or equal to 1.')
    if (!integer(training.batch_size, 1)) issue('batch_size', 'Saisir une taille de batch entière supérieure ou égale à 1.', 'Enter an integer batch size greater than or equal to 1.')
    if (!nonnegative(training.learning_rate)) issue('learning_rate', 'Saisir un taux d’apprentissage positif ou nul.', 'Enter a learning rate greater than or equal to zero.')
    if (!nonnegative(training.weight_decay)) issue('weight_decay', 'Saisir une régularisation des poids positive ou nulle.', 'Enter weight decay greater than or equal to zero.')
    if (training.optimizer !== 'adam' && training.optimizer !== 'sgd') issue('optimizer', 'Choisir un optimiseur.', 'Choose an optimizer.')
    if (training.device !== 'cpu' && training.device !== 'cuda') issue('device', 'Choisir CPU ou CUDA.', 'Choose CPU or CUDA.')
  }
  return issues
}
