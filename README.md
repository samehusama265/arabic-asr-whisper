# Arabic ASR: Whisper Fine-Tuned Speech-to-Text

> Deep Learning Based Arabic Audio Understanding and Retrieval System using a fine-tuned Whisper model.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?style=flat)
![Whisper](https://img.shields.io/badge/Model-Whisper--Small-purple?style=flat)
![Gradio](https://img.shields.io/badge/Demo-Gradio-orange?style=flat)

---

## Overview

This project builds an Arabic automatic speech recognition system that converts spoken Arabic audio into text. The system fine-tunes `openai/whisper-small` on Mozilla Common Voice Arabic and provides an interactive Gradio demo for uploading or recording audio, generating transcriptions, and visualizing audio/text statistics.

The project focuses on:

- Arabic speech-to-text transcription
- Fine-tuning Whisper-small on Arabic speech data
- Evaluating model performance using WER and CER
- Building an interactive demo dashboard with waveform, spectrogram, and text-analysis plots
- Summarizing final training and test results in a visual HTML dashboard

---

## System Pipeline

```text
Arabic Audio Input (.wav / .mp3 / microphone)
        ↓
Audio preprocessing and resampling to 16 kHz
        ↓
Whisper-small feature extraction
        ↓
Fine-tuned Whisper ASR model
        ↓
Arabic text transcription
        ↓
Visualization and analysis dashboard
```

---

## Dataset

The model was trained and evaluated using **Mozilla Common Voice Arabic**.

| Split | Samples |
|---|---:|
| Training | 28,869 |
| Validation / Dev | 10,219 |
| Test | 10,498 |
| **Total** | **49,586** |

Arabic text was cleaned by removing diacritics and keeping Arabic characters and spaces only.

---

## Model and Training Setup

| Item | Value |
|---|---|
| Base model | `openai/whisper-small` |
| Task | Arabic speech recognition |
| Sampling rate | 16 kHz |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Effective batch size | 16 |
| Epochs configured | 10 |
| Epochs completed | 7 |
| Early stopping | Epoch 7 |
| Best checkpoint | Epoch 4 |
| Learning rate | 1e-5 |
| Warmup steps | 50 |
| Optimizer | AdamW |
| Mixed precision | Enabled on CUDA |
| Hardware | RTX 3050 Ti, 4 GB VRAM |

The Whisper encoder was frozen to reduce VRAM usage and improve training speed on a 4 GB GPU. The decoder was fine-tuned for Arabic transcription.

---

## Evaluation Metrics

The project uses two standard ASR metrics:

- **WER, Word Error Rate:** measures word-level transcription errors.
- **CER, Character Error Rate:** measures character-level transcription errors.

Lower values are better for both metrics.

---

## Final Results

| Metric | Result |
|---|---:|
| Best Dev WER | 16.37% |
| Best Dev CER | 4.59% |
| Test WER | 31.24% |
| Test CER | 10.83% |
| Empty predictions | 0.0% |
| Dev → Test WER gap | +14.87% |
| Dev → Test CER gap | +6.24% |

The best validation checkpoint was reached at **Epoch 4**. After that, training loss continued to decrease while validation WER increased, indicating overfitting. Early stopping was triggered at **Epoch 7**, and the best checkpoint was used for final testing.

---

## Demo Interface

The project includes a Gradio web interface where the user can upload a `.wav` or `.mp3` file, or record directly from the microphone. The interface returns the Arabic transcription and several analysis plots.

### Transcription Output

![Demo transcription](screenshots/demo_transcription.png)

### Audio Waveform

![Demo waveform](screenshots/demo_waveform.png)

### Frequency Spectrogram

![Demo spectrogram](screenshots/demo_spectrogram.png)

### Word Frequency

![Demo word frequency](screenshots/demo_word_frequency.png)

### Word Complexity

![Demo word complexity](screenshots/demo_word_complexity.png)

### Word Length Distribution

![Demo word length](screenshots/demo_word_length.png)

---

## Results Dashboard

A separate HTML results dashboard summarizes the complete training and evaluation process.

### Results Summary

![Results dashboard summary](screenshots/results_dashboard_summary.png)

### Training Curves

![Results training curves](screenshots/results_training_curves.png)

### Analysis and Insights

![Results analysis insights](screenshots/results_analysis_insights.png)

### Gap Analysis

![Results gap analysis](screenshots/results_gap_analysis.png)

### Per-Epoch Results Table

![Results epoch table](screenshots/results_epoch_table.png)

---

## Key Observations

- The model achieved its best validation performance at **Epoch 4**.
- Best validation scores were **16.37% WER** and **4.59% CER**.
- Final test performance was **31.24% WER** and **10.83% CER** on 10,498 test samples.
- The model produced **zero empty predictions** on the full test set.
- The dev-to-test gap suggests that the test set contains more speaker, accent, or acoustic variability than the capped validation subset used during training.
- Overfitting appeared after Epoch 4, so early stopping was useful.

---

## Technologies Used

- Python
- PyTorch
- Torchaudio
- Hugging Face Transformers
- OpenAI Whisper
- JiWER
- Pandas
- NumPy
- Matplotlib
- Gradio

---

## Project Structure

```text
arabic-speech-to-text/
├── notebook_2_whisper_fine_tuned.ipynb   # Training, evaluation, and demo notebook
├── NLP_NN.docx                           # Project report / description
├── screenshots/                          # Demo and results screenshots
│   ├── demo_transcription.png
│   ├── demo_waveform.png
│   ├── demo_spectrogram.png
│   ├── demo_word_frequency.png
│   ├── demo_word_complexity.png
│   ├── demo_word_length.png
│   ├── results_dashboard_summary.png
│   ├── results_training_curves.png
│   ├── results_analysis_insights.png
│   ├── results_gap_analysis.png
│   └── results_epoch_table.png
└── README.md
```

---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/your-username/arabic-speech-to-text.git
cd arabic-speech-to-text
```

2. Install the required libraries:

```bash
pip install torch torchaudio transformers accelerate openai-whisper librosa soundfile audioread pandas numpy jiwer matplotlib tqdm gradio
```

3. Open the notebook:

```bash
jupyter notebook
```

4. Update the dataset path in the notebook:

```python
CORPUS_ROOT = r"path/to/cv-corpus-ar"
```

5. Run the notebook cells in order to preprocess data, fine-tune the model, evaluate it, and launch the Gradio demo.

---

## Important Notes

- The local `.gradio/` folder should not be uploaded because it can contain local certificate files.
- Model checkpoints can be large, so they are not included in this repository unless explicitly needed.
- Dataset files are not included due to size and licensing considerations.
- To reproduce the full experiment, download Mozilla Common Voice Arabic and update the dataset path inside the notebook.

Recommended `.gitignore`:

```gitignore
.gradio/
.ipynb_checkpoints/
__pycache__/
*.pyc
venv/
env/
.venv/
*.pt
*.pth
*.ckpt
.DS_Store
Thumbs.db
```

---

## Future Improvements

- Evaluate on the full validation set during training instead of a capped subset.
- Unfreeze part or all of the Whisper encoder if more GPU memory is available.
- Add data augmentation such as noise injection and speed perturbation.
- Train longer with a smaller learning rate.
- Add speaker identification and emotion detection as optional extensions.
- Deploy the Gradio demo using Hugging Face Spaces.

---

## License

This project is intended for educational and research purposes.
