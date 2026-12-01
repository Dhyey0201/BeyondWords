# Primary sources and project context

Reviewed December 1, 2026. Public plans can change. API contracts should be rechecked when upgrading dependencies or model names.

- AssemblyAI STT-3.7 announcement: https://www.assemblyai.com/blog/introducing-assemblyai-stt-3-7
- AssemblyAI public roadmap (page marked updated November 3, 2026): https://roadmap.assemblyai.com/
- AssemblyAI upload API: https://www.assemblyai.com/docs/pre-recorded-audio/api-reference/files/upload
- AssemblyAI transcription API: https://www.assemblyai.com/docs/pre-recorded-audio/api-reference/transcripts/submit
- AssemblyAI transcript sentiment documentation: https://www.assemblyai.com/docs/speech-understanding/sentiment-analysis
- Microsoft's WavLM model card, including 16 kHz input requirements: https://huggingface.co/microsoft/wavlm-base-plus
- Original WavLM research/code: https://github.com/microsoft/unilm/tree/master/wavlm
- Decagon's AudioDecisionBench/Decibel release: https://decagon.ai/blog/audiodecisionbench-and-decibel
- AudioDecisionBench dataset card: https://huggingface.co/datasets/decagon-ai/AudioDecisionBench-v0

This project implements one fixed question with conventional task-specific classifiers. It does not reproduce an unreleased AssemblyAI model or claim to answer arbitrary audio questions. The sources motivate the experiment; they do not provide evidence for BeyondWords' own performance.
