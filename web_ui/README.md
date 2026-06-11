# Enhanced Emotion VQA Web UI

Local chat UI for the enhanced VQA pipeline.

Run:

```bash
python3 web_ui/server.py --port 8765
```

For the full live stack, use the optional environment on `code_files_2`:

```bash
/Volumes/code_files_2/datasets/mtech_vqa/envs/optional-vqa-py310/bin/python web_ui/server.py --port 8765
```

Google Translate support is optional. Set one of these before starting the server:

```bash
export GOOGLE_TRANSLATE_API_KEY="your-api-key"
export GOOGLE_CLOUD_TRANSLATE_API_KEY="your-api-key"
```

The visible UI intentionally exposes only image upload and chat. The default runtime configuration is DeepFace + MediaPipe + rich RF compound classifier + Quora word/character LinearSVC fallback + BLIP/BERT general fallback.
