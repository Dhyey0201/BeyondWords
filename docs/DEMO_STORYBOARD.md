# Local technical demo

| Time | Screen action | Narration |
| --- | --- | --- |
| 0:00–0:15 | Start `beyondwords`, open localhost, and show the workbench. | “BeyondWords asks whether delivery helps predict how frustrated a speaker sounds to listeners.” |
| 0:15–0:35 | Switch the calm and tense walkthrough examples and point to the illustrative banner. | “These example values show the comparison layout. The experiment will compare three calibrated heads on the same audio and transcripts.” |
| 0:35–0:55 | Upload a short speech clip cleared for this demo. Play it, show the waveform, and enter its transcript. | “The waveform comes from the uploaded clip. A supplied transcript keeps this request local.” |
| 0:55–1:15 | Analyze, show the unavailable model cards, and export the response. | “The server processed real audio. The JSON includes the transcript source, timings, and unavailable model outputs.” |
| 1:15–1:35 | Show the encoder verification command and its captured output from `RUN_STATUS.md`. | “WavLM embeddings are an engineering check. A held-out listener-rated study will measure whether audio actually helps.” |

Use a fresh session and a personally recorded or redistribution-cleared clip before recording the walkthrough. The local demo uses the manual transcript path. Once a task model and evaluation exist, add the held-out comparison, intervals, and one reviewed failure case.

For a results slide, show the [HaessigDB intensity pilot](HAESSIGDB_PILOT.md). Say “On 80 acted clips from four held-out actors, mean absolute error was 1.86 points from text, 1.73 from audio and 1.71 from both.” Show the 1.50 human rating versus 5.60 combined estimate as a failure example. The workbench walkthrough remains illustrative.
