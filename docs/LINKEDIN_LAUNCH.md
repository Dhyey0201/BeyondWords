# LinkedIn draft

I've been building BeyondWords, a local research prototype for a question I keep coming back to: when listeners hear frustration, how much of that signal is in the words, and how much is in the delivery?

The workbench accepts real audio, displays the waveform, and exports the analysis response. The training pipeline is designed to compare a transcript model, a frozen WavLM audio model, and a combined model on the same held-out speakers, with calibration fitted on a separate validation split.

The current demo shows the interface and audio pipeline. Its walkthrough uses illustrative scores, and real requests show unavailable predictions until task models are installed. The next milestone is to collect independent listener ratings and measure whether the combined model actually helps.

[Attach a locally recorded demo once the clip is cleared for public use.]

## Public demo draft

I built BeyondWords to test how much a transcript leaves out when a listener judges how frustrated someone sounds.

I compared three models on 80 human-rated speech clips from HaessigDB, holding out one of four actors at a time. On a 1–10 intensity scale, the transcript model had a mean absolute error of 1.86 points. Frozen WavLM audio brought it to 1.73, and combining audio and text brought it to 1.71.

The combined model beat text alone for all four held-out actors. The improvement over audio alone was much smaller. The clips came from acted English support calls, so the next question is whether the pattern holds on everyday speech with more speakers.

Try BeyondWords. Upload a short clip, let AssemblyAI transcribe it or paste your own transcript, and compare the three estimates. [Live demo](https://beyondwords.3-21-104-84.sslip.io/) · [Source and results](https://github.com/Dhyey0201/BeyondWords)
