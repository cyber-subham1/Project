# Enhanced CPU-Friendly Compound Emotion VQA

This implementation upgrades the Goel et al. 2024 pipeline without requiring a
large GPU training run. It keeps the original paper's modular spirit, but makes
the emotion layer structured, auditable, and directly answerable.

## Architecture

```text
image
-> optional captioner
-> face analyzer
-> basic emotion scores, landmarks, blendshapes, action units
-> lightweight compound classifier or rule fallback
-> structured EmotionState
-> question router
   -> deterministic state answerer for emotion/count/polarity questions
   -> known-question matcher using SBERT if installed, TF-IDF otherwise
   -> optional QA backend for general questions
```

The important change is that emotion questions no longer depend on BERT reading a
handwritten caption correctly. The model first builds an `EmotionState`, then
answers presence/count/list/polarity questions from that state.

## Files Added

- `enhanced_vqa/schemas.py`: `EmotionState` and `FaceObservation`.
- `enhanced_vqa/taxonomy.py`: basic emotions, compound labels, aliases, FACS hints.
- `enhanced_vqa/question_router.py`: transparent question-type router.
- `enhanced_vqa/answering.py`: deterministic emotion VQA answerer.
- `enhanced_vqa/similarity.py`: SBERT or TF-IDF known-question fallback.
- `enhanced_vqa/features.py`: CPU feature engineering from landmarks, blendshapes, AUs, and basic scores.
- `enhanced_vqa/compound_classifier.py`: trainable scikit-learn compound classifier plus rule fallback.
- `enhanced_vqa/perception.py`: optional DeepFace and MediaPipe Face Landmarker integration.
- `enhanced_vqa/captioning.py`: frozen BLIP caption/VQA and BERT QA backend adapters.
- `enhanced_vqa/detectors.py`: optional analyzers and label-state builders.
- `enhanced_vqa/pipeline.py`: end-to-end orchestration.
- `scripts/enhanced_vqa_demo.py`: label-only smoke demo.
- `scripts/train_lightweight_compound.py`: CPU classifier training from numeric CSV features.
- `scripts/extract_raf_mat_features.py`: export official RAF `.mat` feature matrices to CSV.
- `scripts/evaluate_compound_classifier.py`: macro-F1/classification-report/confusion-matrix evaluator.
- `scripts/evaluate_pipeline_vqa.py`: optional image-level pipeline evaluator with DeepFace/MediaPipe/BLIP/BERT hooks.
- `scripts/evaluate_emotion_vqa.py`: state-grounded VQA evaluator, including classifier-predicted states.

## Quick Smoke Demo

```bash
python3 scripts/enhanced_vqa_demo.py \
  --label happily_surprised \
  --question "Is anyone happy?"
```

Expected answer: `yes`.

```bash
python3 scripts/enhanced_vqa_demo.py \
  --label happily_surprised \
  --question "How many people are sad?"
```

Expected answer: `0`.

## CPU Training Path

Create a CSV where each row is one face and the label column is one of the 11 RAF-DB
compound labels. Numeric feature columns can include any mixture of:

- `basic_happy`, `basic_sad`, ...
- `au_AU06`, `au_AU12`, ...
- `blendshape_mouthSmileLeft`, ...
- `geom_mouth_open_ratio`, ...

Then train:

```bash
python3 scripts/train_lightweight_compound.py \
  --csv features/raf_compound_features.csv \
  --label-column label \
  --model-type logreg \
  --model-out models/lightweight_compound.pkl
```

Use `--model-type random_forest` for a stronger but heavier CPU baseline, or
`--model-type hierarchical_logreg` for the component-first model:

```bash
python3 scripts/train_lightweight_compound.py \
  --csv features/raf_compound_features.csv \
  --label-column label \
  --model-type hierarchical_logreg \
  --train-split train \
  --test-split test \
  --model-out models/lightweight_compound_hierarchical.pkl
```

## Dataset Entry Points

This repo now has explicit entry points for the three datasets in the project:

### RAF-DB

RAF-DB is the source for facial emotion labels and emotion VQA samples.
The downloaded Kaggle mirror at `shuvoalok/raf-db-dataset` is a 7-class
basic-expression layout, so the prep script auto-detects it as `basic`.
For the paper's 11-class compound subset, pass the official compound label file
with `--label-space compound`.

```bash
python3 scripts/prepare_rafdb_emotion_vqa.py \
  --labels /Volumes/code_files_2/datasets/mtech_vqa/raf_db/train_labels.csv \
  --image-root /Volumes/code_files_2/datasets/mtech_vqa/raf_db/DATASET \
  --out data/rafdb_train_emotion_vqa.jsonl
```

The script supports the paper's 1-based compound label order and emits the
multi-task VQA rows used by the structured answerer.

### Flickr8k

Flickr8k remains the source for general caption supervision.

```bash
python3 scripts/prepare_flickr8k_captions.py \
  --tokens /Volumes/code_files_2/datasets/mtech_vqa/flickr8k/captions.txt \
  --image-root /Volumes/code_files_2/datasets/mtech_vqa/flickr8k/Images \
  --out data/flickr8k_captions.jsonl
```

### Quora Question Pairs

Quora Question Pairs is the trainable similar-question fallback.

```bash
python3 scripts/train_quora_similarity.py \
  --csv /Volumes/code_files_2/datasets/mtech_vqa/quora_question_pairs/questions.csv \
  --model-out models/quora_similarity.pkl
```

The default runtime still falls back to TF-IDF if no trained Quora model is
loaded, so the pipeline remains usable before this model is trained.

Current external-drive prepared artifacts:

- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_train_basic_vqa.jsonl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_test_basic_vqa.jsonl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/flickr8k_captions.jsonl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/quora_similarity_100k.pkl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/quora_similarity_100k.report.json`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_vqa.jsonl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_cpu_features.csv`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_features.csv`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.pkl`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.eval.json`
- `/Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical_vqa_vs_paper.json`

## Scanning the 11-Class Compound Dataset

The official `compound.zip` archive is already unpacked at:

```text
/Volumes/code_files_2/datasets/mtech_vqa/raf_db_compound/compound
```

It uses the official RAF compound layout with labels in
`EmoLabel/list_patition_label.txt` and images in `Image/aligned`. Scan it into
the canonical manifest format:

```bash
python3 scripts/scan_emotion_dataset.py \
  --root /Volumes/code_files_2/datasets/mtech_vqa/raf_db_compound/compound/Image/aligned \
  --labels /Volumes/code_files_2/datasets/mtech_vqa/raf_db_compound/compound/EmoLabel/list_patition_label.txt \
  --label-space compound \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv
```

The scanner also supports class folders such as `train/1`, `test/1`, ...,
`train/11`, `test/11`. It maps numeric labels using the paper's 11-class order.

Then extract CPU image/face features:

```bash
python3 scripts/extract_cpu_face_features.py \
  --manifest /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_cpu_features.csv \
  --continue-on-error
```

Optional richer feature extraction can add DeepFace basic emotion probabilities
and MediaPipe Face Landmarker landmarks/blendshapes when those dependencies and
the `.task` model asset are installed:

```bash
python3 scripts/extract_cpu_face_features.py \
  --manifest /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_rich_features.csv \
  --use-deepface \
  --mediapipe-model /Volumes/code_files_2/datasets/mtech_vqa/models/face_landmarker.task \
  --continue-on-error
```

The archive also includes frozen RAF feature matrices. Export DLP-CNN features:

```bash
python3 scripts/extract_raf_mat_features.py \
  --manifest /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv \
  --mat /Volumes/code_files_2/datasets/mtech_vqa/raf_db_compound/compound/Feature/DLP-CNN.mat \
  --prefix dlp \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_features.csv
```

Then train lightweight compound classifiers:

```bash
python3 scripts/train_lightweight_compound.py \
  --csv /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_cpu_features.csv \
  --label-column label \
  --model-type random_forest \
  --train-split train \
  --test-split test \
  --model-out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_cpu_rf.pkl
```

```bash
python3 scripts/train_lightweight_compound.py \
  --csv /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_features.csv \
  --label-column label \
  --model-type hierarchical_logreg \
  --train-split train \
  --test-split test \
  --model-out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.pkl
```

Evaluate macro-F1 and confusion matrix:

```bash
python3 scripts/evaluate_compound_classifier.py \
  --csv /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_features.csv \
  --model /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.pkl \
  --split test \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.eval.json
```

Generate structured VQA samples and compare against the paper's 74% VQA result:

```bash
python3 scripts/build_emotion_vqa_dataset.py \
  --csv /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_manifest.csv \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_vqa.jsonl
```

```bash
python3 scripts/evaluate_emotion_vqa.py \
  --jsonl /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_vqa.jsonl \
  --feature-csv /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_features.csv \
  --compound-model /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.pkl \
  --split test \
  --low-confidence-threshold 0 \
  --out /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical_vqa_vs_paper.json
```

## Current Official Compound Results

Official RAF compound split:

- Train images: 3,162
- Test images: 792
- Classes: 11
- Missing aligned images: 0

Classifier results on the official test split:

| Model | Features | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|
| Random Forest | CPU image/face features | 0.3106 | 0.1572 | 0.2631 |
| Logistic Regression | RAF DLP-CNN frozen features | 0.4710 | 0.3620 | 0.4638 |
| Hierarchical Logistic Regression | RAF DLP-CNN frozen features | 0.4949 | 0.3700 | 0.4941 |

End-to-end structured compound-emotion VQA on generated test samples:

- Accuracy: 0.7624
- Total questions: 9,504
- Correct answers: 7,246
- Paper baseline used for comparison: 0.7400
- Absolute delta: +0.0224
- Relative delta: +3.03%

This comparison uses the classifier-predicted structured emotion state, not the
ground-truth label state. It is still a generated structured-emotion VQA set, so
it should be reported separately from any human-authored VQA benchmark.

## Frozen General Backends

General non-emotion questions can be routed to optional frozen backends:

```bash
python3 scripts/evaluate_pipeline_vqa.py \
  --jsonl data/general_or_mixed_vqa.jsonl \
  --compound-model /Volumes/code_files_2/datasets/mtech_vqa/derived/rafdb_compound_dlp_hierarchical.pkl \
  --use-deepface \
  --mediapipe-model /Volumes/code_files_2/datasets/mtech_vqa/models/face_landmarker.task \
  --captioner blip \
  --qa-backend blip
```

Use `--qa-backend bert` when the answer should come from caption/context text,
and `--qa-backend blip` when the image should be passed directly to a frozen VQA
model. These backends are lazy-loaded so the core CPU pipeline still works
without downloading large Hugging Face models.

## Paper Enhancement Claim

This supports a cleaner paper claim:

> We improve compound-emotion VQA by replacing caption-only emotion context with a
> structured visual-emotion state, a question router, direct state-grounded
> answering, and a lightweight CPU-trainable compound classifier over facial
> action and geometry features.

This is a more defensible enhancement than only swapping the answer model, because
it addresses the original paper's weakest link: BERT can only answer what the
caption text happens to state.
