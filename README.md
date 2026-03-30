# Audio Emotion Classifier (Wav2Vec 2.0)

A proof-of-concept (PoC) using Wav2Vec 2.0 to classify emotions from raw audio. It uses a "partial-freeze" fine-tuning strategy to adapt a massive pretrained transformer to a small, specific dataset.

Core Architecture
- Backbone: facebook/wav2vec2-base (Frozen CNN + Bottom 6 Transformer layers).
- Head: Custom MLP (256 units → GELU → Dropout → 7 Classes).
- Logic: Audio is resampled to 16kHz, sliced to 4s, and mean-pooled before classification.
