import type { Locale } from '../content/curriculum'

const messages: Record<string, string> = {
  'Network Error': 'Le serveur est injoignable. Vérifier la connexion puis réessayer.',
  'Failed to fetch': 'Le serveur est injoignable. Vérifier la connexion puis réessayer.',
  'Unknown error': 'Une erreur est survenue. Réessayer ou consulter le journal de la tentative.',
  'Not Found': 'La ressource demandée est introuvable.',
  'Not found': 'La ressource demandée est introuvable.',
  'Project not found': 'Ce projet est introuvable. Recharger la liste des projets.',
  'Run not found': 'Cette tentative est introuvable. Recharger la liste des tentatives.',
  'Choose normalization before starting.': 'Choisir une normalisation dans les réglages des données avant de lancer l’entraînement.',
  'Select a saved language model.': 'Sélectionner un modèle de langage sauvegardé.',
  'Stop the source attempt before using its saved model.': 'Arrêter la tentative source avant d’utiliser son modèle sauvegardé.',
  'This attempt has no saved language model.': 'Cette tentative ne contient pas de modèle de langage sauvegardé.',
  'This attempt has no recorded initial checkpoint. Train a new model to preserve its initial weights.': 'Cette tentative ne possède pas de checkpoint initial conservé. Un nouvel entraînement en conservera un avant sa première mise à jour.',
  'Wait for a saved checkpoint from a finished or stopped attempt.': 'Attendre la fin de l’entraînement ou l’arrêter, puis sélectionner un checkpoint sauvegardé.',
  'This attempt has no finished checkpoint to export.': 'Cette tentative ne contient pas encore de checkpoint à exporter. Attendre la fin de l’entraînement ou sélectionner une autre tentative.',
  'Wait for two completed attempts before checking their final checkpoints.': 'Attendre que les deux tentatives soient terminées avant de comparer leurs checkpoints finaux.',
  'Both attempts need a saved final checkpoint.': 'Les deux tentatives doivent contenir un checkpoint final sauvegardé.',
  'Select the saved initial or final checkpoint.': 'Sélectionner le checkpoint initial ou final sauvegardé.',
  'The saved attempt has no chapter reference.': 'La tentative enregistrée ne référence aucun chapitre.',
  'The saved attempt does not belong to this chapter project.': 'Cette tentative n’appartient pas au projet de ce chapitre.',
  'The saved project does not belong to this chapter.': 'Ce projet n’appartient pas au chapitre indiqué.',
  'Top-p must be greater than zero and at most one.': 'Top-p doit être strictement supérieur à 0 et inférieur ou égal à 1.',
  'The model must produce finite next-token logits.': 'Le modèle produit des scores non finis. Consulter les réglages et le journal de l’entraînement.',
  'Model exported successfully': 'Modèle exporté.',
  'Model uploaded successfully': 'Modèle publié sur Hugging Face.',
}

/** Localize actions and common failures; preserve unknown diagnostics as technical detail. */
export function localizeError(message: string, locale: Locale): string {
  if (locale !== 'fr' || !message) return message
  if (Object.prototype.hasOwnProperty.call(messages, message)) return messages[message]
  if (/^Request failed with status code \d+$/.test(message)) return `Le serveur a refusé la demande (HTTP ${message.match(/\d+$/)?.[0]}).`
  if (/^EducationError: /.test(message)) return localizeError(message.slice(16), locale)
  const dimensions = message.match(/^Layer expects (\d+) inputs; its predecessor outputs (\d+)\.$/)
  if (dimensions) return `Cette couche attend ${dimensions[1]} valeurs, mais la précédente en produit ${dimensions[2]}.`
  const dataset = message.match(/^The dataset has (\d+) inputs; the graph expects (\d+)\.$/)
  if (dataset) return `Les données fournissent ${dataset[1]} valeurs, mais le réseau en attend ${dataset[2]}.`
  if (message.startsWith('La demande a échoué.')) return message
  return `La demande a échoué. Détail technique : ${message}`
}
