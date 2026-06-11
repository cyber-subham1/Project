# Structured Emotion-Aware Visual Question Answering (VQA) with Compound Emotions

Welcome to the official repository for the **Structured Emotion-Aware Visual Question Answering (VQA)** system. This CPU-friendly, modular project moves away from fragile, caption-centric emotion VQA models by introducing a typed, machine-queryable **`EmotionState`** object as the primary reasoning substrate.

---

## 📖 Table of Contents
1. [Project Architecture](#-project-architecture)
2. [Folder Contents](#-folder-contents)
3. [Environment Setup & Installation](#-environment-setup--installation)
4. [Dataset & Model Configuration](#-dataset--model-configuration)
5. [Execution Guide](#-execution-guide)
6. [Empirical Benchmarks](#-empirical-benchmarks)

---

## 🧠 Project Architecture

Traditional emotion-aware VQA pipelines route all reasoning through an intermediate text caption. This design limits performance due to information omission by the captioner, unreliable text span extraction, and an inability to handle structured queries. This system addresses these issues with a modular, 5-layer pipeline:

```text
       [Input Image + Question]
                  │
                  ▼
          Perception Layer (DeepFace CNN + MediaPipe Face Mesh)
                  │
                  ▼
    Lightweight Hierarchical Compound Classifier (Stage 1 & 2)
                  │
                  ▼
             EmotionState (Typed JSON-like Intermediate Object)
                  │
                  ▼
      QuestionRouter (Priority-Ordered 9-Category Routing)
                  │
                  ▼
         Answering Layer (Deterministic Answering Engine)
                  │
                  ▼
    [Fallback: 5-Stage Similarity Cascade / BLIP / BERT QA]
                  │
                  ▼
       [Answer + Confidence + Evidence]
```

### 1. Perception Layer
- **DeepFace:** Extracts a 7-class basic emotion probability vector using a pre-trained CNN.
- **MediaPipe Face Mesh:** Extracts 478 normalised 3D landmarks, 52 blendshape coefficients, 15 approximated Action Units (FACS), and 5 geometric face ratios.

### 2. Hierarchical Compound Classifier
- **Stage 1 (Component Prediction):** Uses a multi-output classifier containing 6 independent binary Logistic Regression models to predict component-level basic emotions.
- **Stage 2 (Compositional Scoring):** Combines component probabilities into joint compositional scores for 11 compound emotion categories, regularised by non-component penalties.

### 3. Structured Emotion State
Aggregates per-face observations into an immutable `EmotionState` object. It provides deterministic query APIs (`count_basic()`, `count_compound()`, `present_basic()`, `to_context()`) to completely bypass language models during the answering phase for emotion queries.

### 4. Typed Question Router & Deterministic Answerer
- The **QuestionRouter** uses regex-based patterns and long-term alias maps to route queries into 9 categories: `COUNT`, `POLARITY`, `COMPONENT_LIST`, `COMPOUND_CLASS`, `LIST`, `MAJORITY`, `BASIC_PRESENCE`, `COMPOUND_PRESENCE`, and `GENERAL`.
- The **Answerer** executes deterministic lookups over the `EmotionState` to generate precise responses along with an audit trail of evidence and confidence scores.

### 5. Multi-Stage Similarity Cascade
If the deterministic answerer abstains due to low confidence ($\tau_{\text{low}} < 0.25$) or the query is `GENERAL`, a 5-stage cascade matches it to a known question-answer bank:
- **Stage 1:** Exact Normalised String Match.
- **Stage 2:** Quora Word+Character-level `LinearSVC` duplicate detector.
- **Stage 3:** Sentence-BERT (`all-MiniLM-L6-v2`) cosine similarity.
- **Stage 4:** Token-level 1--2-gram TF-IDF cosine similarity.
- **Stage 5:** Jaccard token overlap.

### 6. Frozen Fallback Backends
When all other stages fail, the query falls back to a frozen pretrained **BLIP-VQA** model (for visual reasoning) or **BERT Extractive QA** (for reading the serialised `EmotionState` text context).

---

## 📁 Folder Contents

- **`enhanced_vqa/`**: The core package directory:
  - `schemas.py`: Contains dataclasses for `FaceObservation` and `EmotionState`.
  - `taxonomy.py`: Emotion class aliases and FACS Action Unit mapping configurations.
  - `perception.py`: Integrations for DeepFace and MediaPipe Face Landmarker.
  - `detectors.py`: OpenCV face bounding box and image feature baseline generators.
  - `compound_classifier.py`: The `HierarchicalCompoundClassifier` implementation.
  - `question_router.py`: Regex-based question type routing logic.
  - `answering.py`: The deterministic `EmotionQuestionAnswerer`.
  - `similarity.py`: The 5-stage known-question similarity matcher.
  - `question_pair_classifier.py`: Word/character TF-IDF vectorizer and SVM duplicate model.
  - `pipeline.py`: Coordinates the end-to-end VQA execution path.
- **`scripts/`**: CLI tools to run, train, and evaluate the modules:
  - `enhanced_vqa_demo.py`: Fast CLI pipeline smoke demo.
  - `train_lightweight_compound.py`: Trains the compound emotion classifiers.
  - `train_quora_similarity.py`: Trains the LinearSVC similarity model.
  - `evaluate_compound_classifier.py`: Evaluates classifiers on the RAF-DB test set.
  - `evaluate_emotion_vqa.py`: Evaluates the VQA pipeline on the structured dataset.
  - `extract_raf_mat_features.py` / `extract_cpu_face_features.py`: Feature extraction tools.
- **`web_ui/`**: Local web UI for pipeline visualization:
  - `server.py`: Standard-library HTTP server hosting the local UI and API endpoints.
  - `static/`: Contains HTML, CSS, JavaScript, and asset files for the browser app.
- **`tests/`**: Unit tests for routing, answering, and pipeline integration.
- **`ENHANCED_CPU_VQA_IMPLEMENTATION.md`**: Technical notes, requirements, and metric summaries.

---

## 📦 Environment Setup & Installation

The project is designed to run efficiently on standard CPU architectures without needing a GPU.

### 1. Prerequisites
Ensure you have **Python 3.10** installed. 
On Linux or WSL2 (Ubuntu), install the necessary system dependencies for image handling (OpenCV):
```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip build-essential libgl1 libglib2.0-0
```

### 2. Virtual Environment Setup
From the `mtech_submission` root directory:
```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install Packages
Install the core CPU libraries first:
```bash
python -m pip install numpy pandas scipy scikit-learn pillow opencv-python pytest
```
If you wish to use live image analysis (perception layer and neural fallbacks), install the rich dependency stack:
```bash
python -m pip install deepface mediapipe tensorflow
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers sentence-transformers accelerate
```

---

## ⚙️ Dataset & Model Configuration

Large datasets and pre-trained weights are stored outside the code submission directory. Configure where these are cached using the environment variable **`MTECH_VQA_DATA_ROOT`** (or **`DATA_ROOT`**):

```bash
export MTECH_VQA_DATA_ROOT="/path/to/your/datasets/mtech_vqa"
export DATA_ROOT=$MTECH_VQA_DATA_ROOT
export DERIVED=$DATA_ROOT/derived
export MODEL_ROOT=$DATA_ROOT/models
```

### 1. Pre-trained Weights & Models
Ensure the following directories are structured:
- **MediaPipe Task:** Place the pre-downloaded Face Landmarker task model at:
  `$MODEL_ROOT/mediapipe/face_landmarker.task`
- **Hugging Face Cache:** Set the cache pathways before running neural fallbacks:
  ```bash
  export HF_HOME=$MODEL_ROOT/huggingface
  export SENTENCE_TRANSFORMERS_HOME=$MODEL_ROOT/sentence_transformers
  export DEEPFACE_HOME=$MODEL_ROOT/deepface
  ```

---

## 💻 Execution Guide

### 1. Run Core Smoke Tests
Verify package functionality and API bindings:
```bash
python -m unittest discover -s tests -v
```

### 2. Evaluate the Pipeline (CLI Demo)
You can test query evaluation on mock image states without downloading deep networks:
```bash
python scripts/enhanced_vqa_demo.py --label happily_surprised --question "Is anyone happy?"
```

### 3. Train the Compound Classifier
Train the hierarchical compound classifier on precomputed features:
```bash
python scripts/train_lightweight_compound.py \
  --csv "$DERIVED/rafdb_compound_dlp_features.csv" \
  --label-column label \
  --model-type hierarchical_logreg \
  --model-out "$DERIVED/rafdb_compound_dlp_hierarchical.pkl"
```

### 4. Launch the Browser-Based UI
Run the local HTTP server:
```bash
python web_ui/server.py --host 127.0.0.1 --port 8765
```
Navigate to **`http://127.0.0.1:8765`** in your browser. The web UI allows you to upload local images, select languages (17 languages supported), execute chat queries, and inspect visual confidence bounding boxes and the backend reasoning log.

---

## 📊 Empirical Benchmarks

The system was evaluated against baseline models on the RAF-DB Compound partition and the Quora Question Pairs (QQP) benchmark:

| Benchmark | Baseline Model | Proposed DLP Hierarchical | Accuracy Gain |
| :--- | :---: | :---: | :---: |
| **VQA Accuracy (Basic-Presence Subset)** | 74.00% (Goel et al.) | **81.52%** | **+7.52 pp** |
| **VQA Accuracy (Full 9,504 Qs Set)** | 74.00% (OFA/Caption) | **76.23%** | **+2.23 pp** |
| **Compound Emotion Classification** | 43.20% (Base CNN) | **49.49%** | **+6.29 pp** |
| **Paraphrase Similarity Detection** | 81.54% (Random Forest) | **86.20%** | **+4.66 pp** |
