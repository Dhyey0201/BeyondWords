# Listener annotation guide

Question: **Does this speaker sound frustrated in this clip?**

Frustration can sound like impatience, exasperation, or dissatisfaction. Base the judgment on the recording, including words and delivery. Loudness alone is not sufficient. Do not guess personal characteristics or the speaker's private internal state.

Answer `1` for yes, `0` for no, or `unsure` when the clip cannot support a judgment. Listen independently before discussing examples with another rater. Raters should not see the intended acting instruction or other raters' answers.

Use `data/annotation_template.csv` columns:

| Column | Entry |
| --- | --- |
| clip_id | ID matching the recording manifest |
| rater_id | Anonymous ID, consistent for that rater |
| frustrated | `1`, `0`, or `unsure` |
| comment | Optional short ambiguity or audio-quality note |

Obtain at least three decisive ratings for an initial pilot. Keep unsure votes in the raw file; the aggregator does not treat them as negative. It rejects duplicate votes by a rater and excludes exact ties or insufficiently rated clips from its output.

Document how many clips were omitted and why. Report agreement on the complete rating set as well as model scores. If most listeners disagree, the application should reflect uncertainty rather than declaring a definitive emotion.

Before recording, ask participants separately whether their audio may be used for local research/training and whether it may be published in a public demo or dataset. A person can permit the first without permitting the second. Retain those choices with your private collection records; do not put participant identities into the public CSV.

## Run a collection round

1. Record 3–15 second clips from consenting speakers. Include matched scripts with different deliveries and ordinary conversation. Log research-use, external transcription, and public-demo permissions separately.
2. Keep originals under `data/audio/` and consent records under `data/private/`. Give each derived clip a unique clip ID while keeping its source recording and speaker IDs. Add transcripts and script-family IDs using the manifest template.
3. Give each listener a shuffled list of anonymous clip IDs and corresponding audio only. Collect their own copies of the rating CSV. Aim for three independent decisive votes per clip and retain unsure votes. Keep a log of exclusions and incomplete ratings.
4. Combine the CSV rows under one header, preserving anonymous listener IDs. Run the aggregation and fixed speaker split commands in the README. Check that every split supports the intended comparisons before freezing it.

## Start with a small practice round

Ask two volunteers who agree to local research use to record three short clips each. Each can say “Okay, that’s fine” twice with different deliveries, then record a short natural response. Label them with neutral IDs such as `s01-01.wav`. Give three listeners the six clips and ask each person to answer “Does this speaker sound frustrated?” with **yes**, **no**, or **unsure**. Keep the delivery instructions out of the listening round.

To hand off a practice round, provide the folder of audio, a short consent note, and each listener’s answers by filename. Plain text is sufficient. The practice round checks that instructions and audio are clear. Use the larger pilot described in [the experiment protocol](EXPERIMENT.md) for training and a speaker-held-out comparison.
