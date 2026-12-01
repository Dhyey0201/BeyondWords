# BeyondWords pilot dataset card

**Status:** schema and annotation instructions only. This repository contains no participant audio, real annotations, or benchmark scores.

**Purpose:** test whether acoustic information helps predict listener-perceived frustration beyond transcript information.

**Planned composition:** a documented mix of matched scripted utterances and ordinary conversation, anonymous speaker/recording/script IDs, multiple independent listener votes. Record language, recording conditions, collection process, permissions, and inclusion/exclusion criteria.

**Labels:** `frustration_rating` is the fraction of decisive listener ratings saying yes. Preserve raw yes/no/unsure votes. A fraction is a distribution of observed judgments, not an objective measurement of someone's emotion.

**Partitions:** fixed train/validation/test with no shared speaker or source recording. Source variants retain recording identity. Report script overlap; strict content-generalization experiments must hold script families out too.

**Required reporting:** clip and speaker counts, class prevalence, agreement, omitted/tied/unsure counts, recording conditions, and which recordings are authorized for redistribution.

**Licenses:** the project's MIT code license does not license recordings or third-party data. Preserve the original conditions of any external audio. Do not publish the user's résumé or participant identities in the dataset.

## External data review

USC's IEMOCAP includes a native frustration category, multiple annotators, transcripts, and scripted and improvised dialogue from 10 actors. USC distributes the data through a release form and license. A licensed copy was unavailable in this workspace. The original protocol allowed categorical selections, so the absence of a frustration selection does not establish a decisive “no” vote under this project's binary question. A future evaluation can report the original categorical target separately or collect binary audio-only votes under the applicable permissions. Keep the paired actors in a dialogue session together if their context or recording conditions could leak across partitions. [USC release](https://sail.usc.edu/iemocap/iemocap_release.htm) · [USC paper](https://sail.usc.edu/publications/files/05585726.pdf)

Free Spoken Digit Dataset clip `0_jackson_0.wav` was selected as a human speech fixture for engineering checks. No listener ratings or task evidence are drawn from it. [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)

### Additional sources reviewed

- **HaessigDB** provides English audio, transcripts and listener-rated frustration intensity from four professional actors in scripted banking calls. The released 1–10 means support a separate intensity experiment. They cannot recover individual yes/no judgments, and a three-way speaker split would leave very few held-out speakers. [Publisher dataset record](https://zenodo.org/records/18745894)
- **Social Signal Bench Audio** includes frustration among its speech signals and distinguishes expert labels from model-generated labels. Access is manually gated. The released expert signal confidence summarizes span-level evidence and cannot recover the binary listener vote fractions needed here. [Publisher dataset card](https://huggingface.co/datasets/Interhuman/social-signal-bench)
- **MSP-Podcast** includes frustration in its perceptual annotation taxonomy. Its primary-emotion procedure answers a different question from an independent yes/no judgment for every clip. It is a candidate source for separately permissioned binary re-rating. [Corpus and annotation documentation](https://lab-msp.com/MSP/MSP-Podcast.html)

A fixed 80-clip HaessigDB subset was subsequently used for the [intensity pilot](HAESSIGDB_PILOT.md). It retains the published 1–10 means and does not supply labels for the binary application.
