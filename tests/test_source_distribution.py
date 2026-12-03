"""Source releases include the learning assets and exclude private working records."""
import importlib.util
import csv
import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('source_release_builder', ROOT/'scripts/build_release.py')
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class SourceDistributionTests(unittest.TestCase):
    def test_private_records_and_generated_data_never_enter_source_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = ['docs/learning-path.md', 'docs/residual-connections.md',
                      'recipes/learning-data/train.txt', 'recipes/learning-data/validation.txt',
                      'gui/frontend/src/content/modern-bricks.json']
            private = ['docs/roadmap-1.0.md', 'docs/release-validation.md',
                       'docs/assets/reference-learning.png', 'docs/release-evidence/local.json',
                       'docs/release-evidence/nested/profile.json',
                       'gui/backend/data/runs/private.json', 'data/private/profile-huggingface.json', 'gui/frontend/node_modules/pkg/index.js',
                       'gui/frontend/dist/index.html', 'src/cache/local.json', '.env']
            for name in public + private:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fixture')
            with patch.object(builder, 'ROOT', root):
                included = {path.relative_to(root).as_posix() for path in builder.sources()}
            self.assertEqual(included, set(public))

    def test_learning_experience_sources_are_distributed(self):
        included = {path.relative_to(ROOT).as_posix() for path in builder.sources()}
        for name in ['gui/backend/api/learning.py', 'gui/backend/project_store.py',
                     'gui/backend/api/projects.py', 'gui/frontend/src/services/projects.ts',
                     'gui/backend/api/profile.py', 'gui/backend/profile_store.py',
                     'gui/frontend/src/context/LocaleContext.tsx',
                     'gui/frontend/src/components/ProfileView.tsx',
                     'gui/frontend/src/components/CurriculumModelTools.tsx',
                     'gui/frontend/src/components/FlowControls.tsx',
                     'gui/frontend/src/content/glossary-fr.ts',
                     'gui/frontend/src/content/mechanism-locale.ts',
                     'gui/frontend/src/content/workshop-help.ts',
                     'gui/frontend/src/content/project-copy.ts',
                     'gui/frontend/src/content/workshop-locale.ts', 'docs/interface.md',
                     'gui/frontend/src/components/ProjectPersistenceNotice.tsx',
                     'recipes/small-model-learning.toml',
                     'recipes/residual-connections.toml', 'recipes/learning-data/train.txt',
                     'recipes/learning-data/validation.txt', 'docs/learning-path.md',
                     'docs/residual-connections.md',
                     'docs/qwen4-small-model.md', 'recipes/qwen4-small-model.toml',
                     'examples/qwen4_small_pretraining.py', 'examples/prepare_bilingual_web.py',
                     'src/data/preference_data.py',
                     'gui/frontend/src/utils/importedRun.ts',
                     'docs/sampling.md', 'src/inference/sampling.py',
                     'gui/backend/api/sampling.py',
                     'gui/frontend/src/components/LabNavigation.tsx',
                     'gui/frontend/src/components/LearningExperiment.tsx',
                     'gui/frontend/src/components/LearningRunComparison.tsx',
                     'gui/frontend/src/components/ResidualDiagram.tsx',
                     'gui/frontend/src/components/SamplingExperiment.tsx',
                     'gui/frontend/src/components/SamplingProbabilities.tsx',
                     'gui/frontend/src/services/sampling.ts',
                     'docs/context-attention.md', 'src/model/attention_observer.py',
                     'gui/backend/api/context_attention.py',
                     'gui/frontend/src/services/contextAttention.ts',
                     'gui/frontend/src/components/ContextAttentionExperiment.tsx',
                     'gui/frontend/src/components/AttentionInspector.tsx']:
            with self.subTest(source=name):
                self.assertIn(name, included)

    def test_symlinks_do_not_add_external_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'source'
            docs = root/'docs'
            docs.mkdir(parents=True)
            outside = Path(tmp)/'external'
            outside.mkdir()
            (outside/'record.md').write_text('fixture')
            (docs/'linked.md').symlink_to(outside/'record.md')
            (docs/'linked-directory').symlink_to(outside, target_is_directory=True)
            with patch.object(builder, 'ROOT', root):
                self.assertEqual(builder.sources(), [])

    def test_classroom_workshop_sources_are_distributed(self):
        included = {path.relative_to(ROOT).as_posix() for path in builder.sources()}
        for name in ['docs/chapters.md',
                     'gui/frontend/src/content/curriculum.ts',
                     'gui/frontend/src/components/CurriculumLab.tsx',
                     'gui/frontend/src/services/education.ts',
                     'gui/backend/education_store.py',
                     'gui/backend/education_process.py',
                     'gui/backend/api/education.py',
                     'src/education/engine.py',
                     'src/education/worker.py',
                     'src/education/data/digits.csv.gz',
                     'src/education/data/README.md',
                     'src/education/data/SCIKIT-LEARN-LICENSE.txt']:
            with self.subTest(source=name):
                self.assertIn(name, included)

    def test_language_workshop_tokenizers_and_offline_corpora_are_distributed(self):
        included = {path.relative_to(ROOT).as_posix() for path in builder.sources()}
        required = ['src/education/tokenizer.py', 'src/education/language_data.py',
                    'src/education/language_model.py', 'src/education/language_training.py',
                    'src/education/tasks.py', 'src/education/corpus.py',
                    'src/education/comparison.py', 'src/education/language_inference.py',
                    'src/education/sampling.py',
                    'gui/frontend/src/components/LanguageInvestigations.tsx',
                    'src/education/verification.py', 'gui/backend/education_achievements.py',
                    'src/education/advanced_ops.py', 'src/education/optimizers.py',
                    'src/education/image_data.py',
                    'gui/frontend/src/components/ChapterImageExamples.tsx',
                    'gui/frontend/public/images/education/NOTICE.md',
                    'gui/frontend/public/images/education/mnist-2.png',
                    'gui/frontend/public/images/education/fashion-mnist-9.png',
                    'src/education/speculation.py', 'src/education/adapters.py',
                    'src/education/post_data.py', 'src/education/post_training.py',
                    'gui/frontend/src/content/advanced-chapters.ts',
                    'gui/frontend/src/content/architecture-dossiers.ts',
                    'gui/frontend/src/components/AdvancedControls.tsx',
                    'gui/frontend/src/components/AdvancedObservations.tsx',
                    'gui/frontend/src/components/ArchitectureReferences.tsx',
                    'gui/frontend/src/components/EducationAchievements.tsx',
                    'gui/frontend/src/services/achievements.ts',
                    'gui/frontend/src/content/dense-chapters.ts',
                    'gui/frontend/src/components/DenseObservations.tsx',
                    'gui/frontend/src/components/PretrainingControls.tsx',
                    'gui/frontend/src/components/NeuronNetwork.tsx',
                    'gui/frontend/src/components/WeightUpdateInspector.tsx',
                    'gui/frontend/src/components/PersonalExamples.tsx',
                    'gui/frontend/src/components/LanguageLearningGuide.tsx',
                    'gui/frontend/src/content/language-tutorial.ts',
                    'gui/frontend/src/components/NumericRunComparison.tsx',
                    'gui/frontend/src/components/DigitDrawing.tsx',
                    'gui/frontend/src/components/ChapterIntroduction.tsx',
                    'gui/frontend/src/components/MechanismOverview.tsx',
                    'gui/frontend/src/content/learning-concepts.ts',
                    'gui/frontend/src/content/numeric-tutorial.ts',
                    'gui/frontend/src/utils/numeric-settings.ts',
                    'src/education/data/language-names.txt',
                    'src/education/data/language-sentences.txt', 'tests/test_education_tokenizer.py']
        for name in required:
            with self.subTest(source=name):
                self.assertIn(name, included)
        for name, count in [('names', 256), ('sentences', 304)]:
            with self.subTest(corpus=name):
                documents = (ROOT / f'src/education/data/language-{name}.txt').read_text(encoding='utf-8').splitlines()
                self.assertEqual(len(documents), count)
                self.assertEqual(len(set(documents)), count)
                self.assertTrue(all(document.strip() for document in documents))

    def test_only_the_bundled_compressed_fixture_is_allowlisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            public = root / 'src/education/data/digits.csv.gz'
            private = root / 'src/education/data/personal-drawings.csv.gz'
            public.parent.mkdir(parents=True)
            public.write_bytes(b'public fixture')
            private.write_bytes(b'private fixture')
            with patch.object(builder, 'ROOT', root):
                included = {path.relative_to(root).as_posix() for path in builder.sources()}
            self.assertEqual(included, {'src/education/data/digits.csv.gz'})

    def test_bundled_digits_have_verified_identity_and_shape(self):
        path = ROOT / 'src/education/data/digits.csv.gz'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '09f66e6debdee2cd2b5ae59e0d6abbb73fc2b0e0185d2e1957e9ebb51e23aa22')
        with gzip.open(path, 'rt') as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 1797)
        self.assertEqual({len(row) for row in rows}, {65})
        self.assertEqual({int(row[-1]) for row in rows}, set(range(10)))
        self.assertTrue(all(0 <= int(float(value)) <= 16 for row in rows for value in row[:-1]))

    def test_explicit_compressed_fixture_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            path = root / 'src/education/data/digits.csv.gz'
            path.parent.mkdir(parents=True)
            outside = Path(tmp) / 'private.csv.gz'
            outside.write_bytes(b'private fixture')
            path.symlink_to(outside)
            with patch.object(builder, 'ROOT', root):
                self.assertEqual(builder.sources(), [])

    def test_explicit_compressed_fixture_cannot_escape_through_a_directory_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            education = root / 'src/education'
            education.mkdir(parents=True)
            outside = Path(tmp) / 'private-data'
            outside.mkdir()
            (outside / 'digits.csv.gz').write_bytes(b'private fixture')
            (education / 'data').symlink_to(outside, target_is_directory=True)
            with patch.object(builder, 'ROOT', root):
                self.assertEqual(builder.sources(), [])


if __name__ == '__main__':
    unittest.main()
