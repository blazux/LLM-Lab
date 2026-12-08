# Curriculum, projects and model tools

The interface opens on **Curriculum**. Each chapter explains one central
concept with a diagram, gives a guided experiment and explains the results
beside the relevant tools. A conclusion is followed by optional variations. **Projects** lists saved chapter
projects alongside independent LLM projects. Opening a chapter project restores
its saved graph and settings without starting training.

Independent projects use the sequence **Model → Data (including the tokenizer) → Training →
Attempts and results**. Chapters 7, 12 and 13 cover tokenization, corpus
preparation and training budgets; chapters 38–40 cover demonstrations, adapters
and preferences. The architecture workshop provides editable layers and blocks.

In **Model Tools**, select the model source:

- **Curriculum**: generate or inspect a saved language model and download its
  standalone ZIP export, including its graph, weights and tokenizer.
- **LLM projects**: use registered checkpoints for generation, supported local
  exports, Hugging Face publication and LoRA merging.

The two checkpoint formats have different loaders. The source selector opens
the appropriate operations; it does not convert the weights or architecture.

Chapter projects and curriculum progress are saved automatically on the Lab
server. Reopening a chapter restores its saved construction and recorded
experiments. The browser also keeps a local recovery copy. Keep the server's
data directory when restarting or replacing the installation. An interrupted
calculation remains recorded as interrupted; reopening it does not restart training.

**Profile** contains progress, achievements and an optional Hugging Face
connection. Saved progress, attempts and achievements belong to the installation
and are shared by browsers connected to it; they do not require a separate
account. Hub credentials are also stored on the server and shared by people
with access to that installation. Connecting Hugging Face does not synchronize achievements.
Removing the profile connection leaves server environment and standard Hub
cache credentials unchanged. Publication remains an explicit action in Model
Tools. Interface language can be changed from any section and is remembered in
the browser.

## Cursus, projets et outils

L’interface s’ouvre sur le **Cursus**. Chaque chapitre explique une notion
centrale avec un schéma, propose une expérience guidée et accompagne la lecture
des résultats près des outils. Une conclusion précède les variantes facultatives. **Projets LLM** rassemble
les projets enregistrés dans les chapitres et les projets libres. Ouvrir un
projet du cursus restaure son graphe et ses réglages sans lancer d’entraînement.

Un projet libre suit les étapes **Réseau → Données (dont le tokenizer) → Entraînement →
Tentatives et résultats**. Les chapitres 7, 12 et 13 abordent la tokenisation,
la préparation des corpus et les budgets ; les chapitres 38 à 40 présentent les
démonstrations, les adaptateurs et les préférences. L’atelier de construction
permet de modifier les couches et les blocs.

Dans **Outils LLM**, choisir l’origine du modèle :

- **Cursus** : générer du texte, inspecter un modèle de langage sauvegardé et
  télécharger son export ZIP autonome avec graphe, poids et tokenizer.
- **Projets LLM** : utiliser les modèles sauvegardés pour la génération,
  les exports pris en charge, la publication Hugging Face et la fusion LoRA.

Les deux formats de sauvegarde utilisent des chargeurs distincts. Le choix de
l’origine ouvre les opérations adaptées ; il ne convertit ni les poids ni
l’architecture.

Les projets des chapitres et la progression du cursus sont enregistrés
automatiquement sur le serveur du Lab. Ouvrir un chapitre restaure sa construction
et ses expériences enregistrées. Le navigateur conserve aussi une copie locale
de récupération. Conserver le répertoire de données du serveur lors d’un
redémarrage ou du remplacement de l’installation. Un calcul interrompu reste
signalé comme interrompu ; le rouvrir ne relance pas l’entraînement.

Le **Profil** regroupe la progression, les succès et une connexion Hugging Face
facultative. La progression, les tentatives et les succès enregistrés appartiennent
à l’installation et sont partagés entre les navigateurs qui s’y connectent ;
aucun compte distinct n’est nécessaire. Le jeton Hub reste aussi sur le serveur,
et sa connexion est partagée par les personnes ayant accès à cette installation.
Hugging Face ne synchronise pas les succès. Retirer la connexion du profil laisse les
identifiants de configuration et du cache standard du serveur inchangés.
La publication reste une action explicite dans Outils LLM. La langue de
l’interface se règle depuis chaque section et reste mémorisée dans le navigateur.
