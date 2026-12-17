# On-device models

Models trained for this app, loaded from the site itself:

- `notes-model/`: the "important points" model used by Transcribe & notes.
  Optional: without it the page picks notes with its built-in rules.
- `twi-asr/` and `twi-en/`: Twi (Akan) speech recognition and Twi→English
  translation, trained on Kaggle with `training/ketewa_twi_kaggle.ipynb`
  (or `ketewa_twi_colab.ipynb`), which pushes them to a `twi-models` branch
  (their files are too big for GitHub's browser upload). Without them, Twi
  shows as not installed.
  - Current models (17 Dec 2026): speech, Whisper base fine-tuned on 40 h of
    Twi/Akan speech, 38.2% word error rate on 300 held-out clips (76 MB);
    translator, Helsinki-NLP opus-mt-mul-en fine-tuned on GhanaNLP's
    human-translated Twi–English sentences plus 200,000 pairs from the
    Pristine Twi–English set, BLEU 16.6 for the int8 files on 500 held-out
    human-translated sentences (112 MB).
  - Training data: GhanaNLP's Akuapem and Twi multispeaker speech sets, the
    GhanaNLP Twi speech-text set, GhanaNLP's Twi–English parallel text, and
    the Pristine Twi–English parallel sentences (CC BY-NC 4.0, non-commercial).

Train the notes model with `training/train_notes_model.ipynb` in Google Colab, then upload the
folder it produces here, keeping this layout:

```
web/models/notes-model/
  config.json
  tokenizer.json
  tokenizer_config.json
  onnx/model_quantized.onnx
```
