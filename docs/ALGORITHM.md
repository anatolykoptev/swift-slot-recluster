# Algorithm

SlotRecluster post-processes the timeline of an end-to-end diarizer with a fixed number of output slots.
Input: the diarizer's spans (slot, start, end) and an embedding function. Output: the same timeline with each
segment assigned to a voice, plus each voice's centroid embedding.

## Steps

1. **Units.** Every span of at least `minUnitSeconds` is cut into equal pieces of at most `maxUnitSeconds`.
   Each piece is embedded once, in batches of 256 ranges per call to the `Embed` closure.
2. **Saturation gate.** A slot is *in use* when its embedded speech is at least `minClusterSeconds` and at
   least `minClusterShare` of the meeting's speech. The diarizer is *saturated* when every one of its
   `slotCount` slots is in use. Only a saturated diarizer has its slots split; a meeting with a free slot keeps
   the diarizer's own division.
3. **Split.** On a saturated diarizer each slot is clustered by spherical k-means for k = 2, 3, … up to
   `maxClusters`. k grows while every pair of cluster centroids has a cosine below `maxCosine` and every cluster
   holds at least `minClusterSeconds` and `minClusterShare` of the slot's speech; the first k that breaks a rule
   stops the search, and the last k that held is kept (1 when k = 2 already fails), as in eDIAR's e-means.
4. **Merge.** Across all slots, two clusters whose duration-weighted centroids reach a cosine of `mergeCosine`
   are one voice. The merge repeats, recomputing the merged centroid each time, until no pair qualifies. This
   runs on every meeting, saturated or not: it can join a person the diarizer gave two slots, and it never
   splits anything.
5. **Short segments.** A span too short to embed takes the voice of the nearest embedded piece of its own slot.
   A slot with nothing long enough to embed stays one voice with an empty embedding.
6. **Labels.** Voices are numbered 0, 1, 2, … by first appearance.

## Defaults

| Setting | Default | Source |
|---|---|---|
| `maxCosine` | 0.6 | eDIAR |
| `minClusterSeconds` | 2 s | eDIAR |
| `minClusterShare` | 3 % | eDIAR |
| `maxClusters` | 8 | this package (eDIAR: 4) |
| `mergeCosine` | 0.7 | this package |
| `minUnitSeconds` | 1.5 s | this package |
| `maxUnitSeconds` | 10 s | this package |

## Differences from eDIAR

[eDIAR](https://github.com/KyuDan1/eDIAR) (arXiv 2611.18529) applies these rules in a 90 s streaming window.
SlotRecluster runs once over the finished meeting, which changes three things:

- **The saturation gate needs a share.** eDIAR counts a slot as in use at 2 s of activity in its 90 s window
  (2.2 %). Over a whole meeting 2 s says nothing: one stray slot of a few seconds would switch splitting on for
  a two-hour meeting. A slot therefore needs both 2 s and 3 % of the meeting's speech, the same bar a cluster
  must clear.
- **Up to 8 clusters per slot instead of 4.** Over a whole meeting one slot can hold more people than in a 90 s
  window. On a 14-speaker meeting where one slot holds five people, DER is 25.5 as the diarizer answers, 16.1
  with at most 4 clusters per slot and 10.0 with at most 8. On the other saturated recordings 4 and 8 give the
  same answer.
- **A cross-slot merge.** A streaming window keeps slot-anchored identities; a whole-meeting pass can instead
  compare every voice with every other. On 27 labelled recordings, centroids of different speakers on different
  slots reach a cosine of 0.585 at most (188 pairs of slots with 20 s or more each), while the same speaker on
  two slots sits at 0.75 and 0.96. 0.7 lies in that gap, and the results do not move anywhere between 0.6 and 0.8.

## Why the gate matters

Splitting every slot of every meeting, without the saturation gate, over-splits ordinary meetings: on AMI
EN2002a DER rises from 8.0 to 13.7 with 44 clusters. With the gate, all 16 AMI test meetings come out
identical to the digit.

## Determinism

k-means is seeded with the unit nearest to the slot's mean direction, then farthest-first; ties go to the lower
index. Slots are processed in sorted order and the merge breaks ties the same way, so the same spans and
embeddings always produce the same segments. Only the embedder can introduce variation.

## Cost

Clustering is O(n · k · iterations) over the embedded pieces, a few thousand for a two-hour meeting. The
embedding pass dominates: with a Core ML WeSpeaker ResNet34 model on an Apple Silicon Mac, a 100-minute
recording (930 pieces) took 3.3 s.

## Errors

- `SplitError.embeddingCount` — the embedder returned a different number of vectors than ranges asked.
- `SplitError.badEmbedding` — a vector with a NaN or infinite value, or of a different length than the first.

Clustering a broken embedding would give a confident wrong answer, so `run` refuses it. The intended fallback is
the diarizer's own labels.
