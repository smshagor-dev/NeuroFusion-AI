# Expanded BCMI verified evidence
Run 47400145180, commit 39e00e8fa51ef93484e1e5382e1d22418188fbe2, artifact 15876313616. Downloaded ZIP SHA-256 5ce6ebed933f622e60d7d7162b65ba25763ee8ddd24c5f13995451262ce963f5 matches workflow. 19 participants, 93 included recordings, 1674 trials, 616 cells. sub-06/run5 absent, sub-17/run2 excluded due to malformed onsets. The study is a same-cohort expansion, not independent replication.

| Protocol | Endpoint | Prior Brier (clean) | Equal Brier (dropout) | RAMF Brier (dropout) | Augmented RAMF Brier (dropout) |
|---|---|---:|---:|---:|---:|
| Subject | Valence | .251552 | .282086 | .273859 | .257179 |
| Subject | Arousal | .247096 | .269644 | .263044 | .248563 |
| Subject + run index | Valence | .251767 | .281853 | .274170 | .256621 |
| Subject + run index | Arousal | .247317 | .270444 | .264890 | .249646 |

Participant-weighted RAMF vs equal dropout differences .008279, .006534, .007752, .005579 respectively; Holm p=.000999900 in each. All six original RAMF vs equal/quality/global contrasts significant per protocol. None of the four augmented RAMF vs augmented equal/prior contrasts significant per protocol. Pooled means differ slightly from equal-participant effects because trial counts vary. Clean RAMF balanced accuracy .512185/.528804 (subject), .514651/.519306 (subject+run). All dropout RAMF variants have higher pooled Brier than prior. No validated superior affect predictor. Reported CIs and sign-flip tests cannot be independently recomputed from aggregates alone. No independent EEG replication; CASE peripheral replication negative. All figures/tables are evidence fragments, not a final manuscript.
