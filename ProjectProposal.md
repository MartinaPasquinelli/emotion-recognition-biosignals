# Project Proposal: Emotion Recognition from Biometric Signals

Project 2.10
Student: Martina Pasquinelli 363700

## Problem and objective

I aim to recognise **positive vs. negative emotional states** from physiological signals only. I will first build a unimodal ECG baseline, then test whether fusing ECG, electrodermal activity (EDA) and respiration improves generalisation to unseen subjects, and finally analyse which signals drive the predictions.

## Dataset

I will use **CASE (Continuously Annotated Signals of Emotion)**, described in [Sharma et al., Scientific Data, 2019](https://www.nature.com/articles/s41597-019-0209-0). Download: [full dataset on Figshare](https://springernature.figshare.com/articles/dataset/CASE_Dataset-full/8869157) (4.24 GB); raw data and code on [GitLab](https://gitlab.com/karan-shr/case_dataset).

- **Participants:** 30 (15 female, 15 male), aged 22-37.
- **Elicitation:** 8 videos, two each intended to be amusing, relaxing, boring and scary (240 participant-video trials).
- **Signals:** ECG, EDA, respiration, blood volume pulse, skin temperature and 3 EMG channels, acquired at 1000 Hz. I will use ECG, EDA and respiration.
- **Labels:** continuous self-reported valence and arousal (joystick, 20 Hz, scale 0.5-9.5).
  I chose CASE because it provides synchronised multimodal signals, a balanced participant group and self-reports for every trial.

**Labelling.** Each trial is labelled positive or negative from the participant’s mean valence relative to the scale midpoint (5). Trials in an ambiguous neutral band (initially 4.5-5.5) are excluded; I will report how many are removed and the resulting class balance.

**Preprocessing.** Signals will be filtered, downsampled (ECG to 250 Hz, EDA and respiration to about 25 Hz), normalised per subject using a pre-stimulus baseline, and cut into 10 s windows with 50% overlap. Window length will be tuned on validation data.

**Split.** Subject-independent 5-fold cross-validation (24 training and 6 test subjects per fold), with some training subjects held out for validation. All windows of a subject stay in the same partition, to avoid data leakage.

## Architecture

1. **Phase 1, unimodal baseline:** a compact 1D-CNN on raw ECG windows (convolution, batch normalisation, ReLU and pooling blocks, then global average pooling and a classifier). An SVM on handcrafted features (e.g. heart rate and heart rate variability) serves as a classical reference. As in audio analysis, I will also compare the raw-signal model with a 2D-CNN on ECG spectrograms.
2. **Phase 2, multimodal fusion:** one 1D-CNN encoder each for ECG, EDA and respiration. I will compare **early (feature-level) fusion**, concatenating the embeddings, with **late (decision-level) fusion**, combining the outputs of unimodal models. As a temporal extension (CNN-RNN), a BiGRU with attention pooling will model sequences of consecutive window embeddings.
3. **Phase 3, interpretability:** SHAP values on the handcrafted-feature model, and modality ablation and permutation importance on the neural models. I will also visualise the attention weights over time.

Training will use class-weighted cross-entropy, the Adam optimiser, dropout, early stopping and light augmentation (jitter, amplitude scaling).

### Architecture rationale

My idea is to start simple and add complexity one step at a time, so that I can tell whether each addition actually helps. Physiological signals are time series, much like the audio waveforms studied in the course, so I start from a 1D-CNN. It can learn local patterns, such as the shape of a heartbeat, and reuses the same weights along time. An MLP on raw samples would need many more parameters, while an LSTM over the 2,500 samples of one ECG window would be slow to train.
I keep the network small because CASE has only 30 subjects and 240 trials, and windows from the same trial are highly correlated. A large model could easily memorise subjects instead of learning emotions, which is also why I do not plan a Transformer encoder. To check that the network is worth its complexity, I compare it with an SVM on handcrafted features. I also compare it with a spectrogram model, to see whether a time-frequency representation works better than the raw ECG.
When I move to several signals, I give ECG, EDA and respiration separate encoders, since they change at different speeds and are sampled at different rates. Early fusion lets the classifier learn interactions between signals, whereas late fusion is simpler and may be more robust when one signal is noisy. Finally, an emotion develops over time and a single 10 s window may miss it. For this reason I add a BiGRU, which has fewer parameters than an LSTM, with attention pooling to show which windows the model weighted most.

## Evaluation metrics

- **Macro F1-score** (primary metric), which weights both classes equally.
- **Balanced accuracy** and **ROC-AUC**, with per-class precision and recall.
- **Confusion matrix**, to inspect the error types.

Metrics will be reported as mean and standard deviation over the five test folds, both per window and per trial (averaging window probabilities), and compared with a majority-class baseline. Training and validation loss curves will be used to check for overfitting.
