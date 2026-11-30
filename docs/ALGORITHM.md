# Algorithm

SlotRecluster post-processes the timeline of an end-to-end diarizer with a fixed number of output slots.
Input: the diarizer's spans (slot, start, end) and an embedding function. Output: the same timeline with each
segment assigned to a voice, plus each voice's centroid embedding.

## Steps

0. **Checks.** `SlotRecluster.plan(spans:slotCount:settings:)` runs first: every check passes before the array of
   pieces is allocated and before the embedder is called, and `run` calls it. It refuses: a setting outside its domain (`maxCosine` and `mergeCosine` finite in -1...1,
   `minClusterShare` finite in 0...1, `minClusterSeconds` and `minUnitSeconds` finite and not negative,
   `maxUnitSeconds` finite and positive, `maxClusters` and `batchSize` at least 1); a `slotCount` below 1; a span with a NaN or
   infinite endpoint or that does not end after it starts; a slot outside `0..<slotCount`; two spans of one slot that
   overlap in time (nested spans included; touching is fine, and spans of different slots may overlap, that is two
   people talking at once); and a request for more than `SlotRecluster.maxPieces` pieces. Spans may be given
   in any order.
1. **Units.** Every span of at least `minUnitSeconds` is cut into equal pieces of at most `maxUnitSeconds`.
   Each piece is embedded once, in batches of at most `batchSize` ranges per call to the `Embed` closure. The closure
   is called serially: the next call starts after the previous one has returned.
2. **Saturation gate.** A slot is *in use* when its embedded speech (the total length of its pieces from step 1)
   is at least `minClusterSeconds` and at least `minClusterShare` of the meeting's embedded speech. The
   diarizer is *saturated* when at least `slotCount` slots are in use, which for a fixed-capacity diarizer
   means all of them. Only a saturated diarizer has its slots split; a meeting with a free slot keeps
   the diarizer's own division.
3. **Split.** On a saturated diarizer each slot is clustered by spherical k-means for k = 2, 3, … up to
   `maxClusters` or the slot's number of pieces, whichever is smaller. k grows while every pair of cluster
   centroids has a cosine below `maxCosine` and every cluster holds at least `minClusterSeconds` and
   `minClusterShare` of the slot's embedded speech; the first k that breaks a rule
   stops the search, and the last k that held is kept (1 when k = 2 already fails), as in eDIAR's e-means.
4. **Merge.** Over all clusters of the meeting, the pair whose duration-weighted centroids have the highest cosine
   is merged while that cosine is at least `mergeCosine`; the merged centroid is recomputed each time, until no pair
   qualifies. Every cluster carries the set of source slots it was built from, a merge unions the sets, and a pair whose
   sets intersect is never eligible. This matches eDIAR's same-slot exclusion: two voices split out of one slot cannot be
   joined again through a third cluster. eDIAR's separate co-activity exclusion is not applied. The merge runs on every
   meeting, saturated or not: it can join a person the diarizer gave two different slots, and it never splits anything.
5. **Short segments.** A span too short to embed takes the voice of the nearest embedded piece of its own slot.
   A slot with nothing long enough to embed stays one voice with an empty embedding.
6. **Labels.** Voices are numbered 0, 1, 2, … in the order the spans are given, so time-sorted spans give
   numbering by first appearance.

Embeddings are normalised once, in Double, right after the embedder answers; later steps use those unit rows (a Float
squared norm overflows for large finite values and underflows for small ones). A voice's centroid is the
duration-weighted mean of its unit rows, scaled to unit length, so every non-empty centroid is unit length within
Float precision.

## Defaults

| Setting | Default | Source |
|---|---|---|
| `maxCosine` | 0.6 | eDIAR |
| `minClusterSeconds` | 2 s | eDIAR |
| `minClusterShare` | 3 % | eDIAR |
| `maxClusters` | 8 | this package (eDIAR: 4) |
| `mergeCosine` | 0.7 | this package (eDIAR: 0.62, with exclusions) |
| `minUnitSeconds` | 1.5 s | this package |
| `maxUnitSeconds` | 10 s | this package |
| `batchSize` | 256 | this package |

## Differences from eDIAR

[eDIAR](https://github.com/KyuDan1/eDIAR) (arXiv 2611.18529) applies these rules in a 90 s streaming window.
SlotRecluster runs once over the finished meeting, which changes three things:

- **The saturation gate needs a share.** eDIAR counts a slot as in use at 2 s of activity in its 90 s window
  (2.2 %). Over a whole meeting 2 s says nothing: one stray slot of a few seconds would switch splitting on for
  a two-hour meeting. A slot therefore needs both 2 s and 3 % of the meeting's embedded speech, the same bar a cluster
  must clear.
- **Up to 8 clusters per slot instead of 4.** Over a whole meeting one slot can hold more people than in a 90 s
  window. On a 14-speaker meeting where one slot holds five people, DER is 25.5 as the diarizer answers, 16.1
  with at most 4 clusters per slot and 10.0 with at most 8. On the other saturated recordings 4 and 8 give the
  same answer.
- **The merge.** eDIAR's offline variant also merges clusters across slots: above a cosine of 0.62, never two groups
  that share a slot, and never two that overlap in time for more than 12 % of the less active one. That cross-slot
  merge is disabled in streaming eDIAR. SlotRecluster matches the same-slot exclusion by carrying each cluster's set
  of source slots through the merge; it does not apply the co-activity exclusion. The centroids are weighted by speech
  duration and recomputed after each join. On 27 labelled
  recordings, centroids of different speakers on different slots reach a cosine of 0.585 at most (188 pairs of slots
  with 20 s or more each), while the same speaker on two slots sits at 0.75 and 0.96. 0.7 lies in that gap.

## Why the gate matters

Splitting every slot of every meeting, without the saturation gate, over-splits ordinary meetings: on AMI
EN2002a DER rises from 8.0 to 13.7 with 44 clusters. With the gate, all 16 AMI test meetings come out
identical to the digit.

## Determinism

k-means is seeded with the unit nearest to the slot's mean direction, then farthest-first; ties go to the lower
index. Slots are processed in sorted order and the merge breaks ties the same way, so the same spans and
embeddings always produce the same segments. Only the embedder can introduce variation.

## Cost

One k-means fit is O(n · k · iterations) over a slot's pieces; the split repeats it for each candidate k, the
merge rescans cluster pairs after each join, and assembly scans all pieces for each span. A
two-hour meeting has a few thousand pieces. Measured workload: a 100-minute recording (930 pieces) on an Apple
Silicon Mac, where the embedding pass with a Core ML WeSpeaker ResNet34 model took 3.3 s and dominated the run.

## Cancellation and progress

`run` is cooperative with Swift concurrency. It checks `Task.checkCancellation()` before and after every call to the
embedder, right after the progress report that starts each later stage (clustering, merging, assembling) and after the
last one (`finished`, just before the result is returned), and at a checkpoint inside the stages: once per slot while
clustering, before every k of a split, before every merge round and before every span while assembling. A cancelled run
throws `CancellationError`, asks the embedder for no further batch and returns no `Outcome`, even when the embedder
itself ignores cancellation. Cancellation is noticed at the next checkpoint, so a stage in progress finishes its current
step first. An error the embedder throws propagates unchanged. The embedder is called serially from the task that called
`run`, so a closure may keep unsynchronised state or hand its work to an actor. The embedder and progress closures
are not `@Sendable`: that would stop a caller from capturing a non-Sendable model.

The optional `progress` handler receives a `Progress` report (stage, completed, total) when the pieces are planned,
after every embedded batch, as clustering, merging and assembling start, and when the result is complete (`finished`). Reports never go backwards: the stage
never decreases, and while embedding `completed` strictly increases up to `total`.

## Errors

- `SplitError.embeddingCount` — a call to the embedder returned a different number of vectors than ranges asked.
- `SplitError.badEmbedding` — an empty vector, a vector with a NaN or infinite value, one of a different
  length than the first, or one of all zeros (no direction; typically a crop the embedder could not embed).
- `SplitError.degenerateCentroid` — the rows of one voice point in opposite directions and their weighted centroid
  cancels (at or below 1e-6 of the total weight), so it has no direction to report.
- `SplitError.invalidSlotCount`, `invalidSpan(index:)`, `slotOutOfRange(index:)`, `overlappingSpans(first:second:)`,
  `invalidSetting(_:)` (the field name), `tooManyPieces` — the checks of step 0, thrown before the embedder is called.
- `CancellationError` — the task was cancelled; see above.
- Any error the embedder throws is passed on unchanged.

Clustering a broken embedding would give a confident wrong answer, so `run` refuses it. The intended fallback is
the diarizer's own labels.
