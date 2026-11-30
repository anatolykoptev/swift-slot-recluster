# SlotRecluster

[![ci](https://github.com/anatolykoptev/swift-slot-recluster/actions/workflows/ci.yml/badge.svg)](https://github.com/anatolykoptev/swift-slot-recluster/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Split the shared output slots of an end-to-end diarizer back into separate speakers.

End-to-end diarizers such as NVIDIA's Nemotron 3 Diarization (a streaming Sortformer) answer with a fixed
number of speaker slots: 8 for Nemotron. On a meeting with 12 or 14 people, several people share a slot and
come out as one speaker. SlotRecluster takes the diarizer's timeline and your speaker-embedding model, splits
a shared slot into the voices its embeddings separate, wherever each holds enough speech, and joins a person the diarizer gave two slots
back into one voice.

- **Swift, Foundation and Accelerate only.** No model, file or network access inside the package. The embedder
  is a closure you pass in, so any speaker-embedding model works: WeSpeaker, pyannote, ECAPA-TDNN or your own.
- **Deterministic.** The same timeline and embeddings always give the same answer.
- **Fast.** On a 100-minute meeting on an Apple Silicon Mac the embedding pass took 3.3 s with a Core ML
  WeSpeaker model, and the clustering a small fraction of that.
- **Safe on meetings that already fit.** A meeting with free slots is never split.

## Results

With Nemotron 3 Diarization as the diarizer and pyannote community-1 WeSpeaker embeddings
(DER from pyannote.metrics, collar 0.25 s):

| recording | real speakers | clusters | DER |
|---|---:|---|---|
| Russian public meeting, 59 min | 12 | 8 → 12 | 14.1 → 3.0 |
| Russian public meeting, 65 min | 14 | 8 → 14 | 25.5 → 10.0 |
| UK Parliament committee, 48 min | 9 | 8 → 9 | 4.7 → 3.7 |
| UK Parliament committee, 60 min | 10 | 8 → 10 | 12.9 → 3.6 |

The other 23 labelled recordings, all 16 AMI test meetings among them, come out identical to the digit or
better. Method and the full table: [docs/RESULTS.md](docs/RESULTS.md).

## Install

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/anatolykoptev/swift-slot-recluster.git", from: "0.1.0"),
],
targets: [
    .target(name: "YourTarget", dependencies: [
        .product(name: "SlotRecluster", package: "swift-slot-recluster"),
    ]),
]
```

Requires macOS 14 or later and Swift 6.0 or later.

## Usage

```swift
import SlotRecluster

// The diarizer's timeline: which slot speaks when, in seconds, non-overlapping.
let spans = diarizerSegments.map {
    SlotRecluster.Span(slot: $0.speakerIndex, start: $0.start, end: $0.end)
}

// Your embedder: one vector per time range of the recording, all of the same length.
let embed: SlotRecluster.Embed = { ranges in
    try await speakerModel.embeddings(for: ranges)
}

let outcome = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(), embed: embed)
for segment in outcome.segments {
    print(segment.start, segment.end, "speaker \(segment.speaker)")
}
```

Each segment also carries its voice's centroid `embedding` (empty for a voice with no segment long enough to
embed). Pass the spans sorted by time to get voices numbered in
order of first appearance. Every threshold is a field of `SlotRecluster.Settings`.

`run` checks its input before it calls the embedder (`SlotRecluster.plan(spans:slotCount:settings:)` is the same
check as a throwing function that returns the pieces to embed). It throws `SplitError.invalidSetting` for a
setting outside its domain, `invalidSlotCount`, `invalidSpan` (NaN or infinite endpoint, or a span that does not end
after it starts), `slotOutOfRange`, `overlappingSpans` (two spans of one slot overlap; spans of different slots may,
and spans may come in any order) and `tooManyPieces` (more than `SlotRecluster.maxPieces`). It throws
`SplitError.embeddingCount` when the embedder answers with another number of vectors than ranges asked and
`SplitError.badEmbedding` when the embedder returns an empty vector, an all-zero vector, a NaN, an infinity or
vectors of different lengths, and `degenerateCentroid` when the rows of one voice cancel out. It passes on the
embedder's own errors. Keep the diarizer's own labels after any of these. Every non-empty centroid in a successful answer is
unit length within Float precision.

`run` honours task cancellation: it checks before and after every embedder call and between the later steps, throws
`CancellationError` and returns no result, even if your embedder ignores cancellation. The embedder is called serially,
at most `Settings.batchSize` ranges (default 256) per call. Pass `progress:` to follow a run (`planned`, then
`embedding` after each batch, then `clustering`, `merging`, `assembling`, `finished`); it is optional, and the four-argument `run` of earlier releases is kept, so existing calls and function references compile unchanged. Cancellation is cooperative: it is noticed at the next checkpoint, and an error your embedder throws propagates unchanged.
`Settings`, `Span`, `Segment`, `Unit`, `Outcome` and `Progress` are `Sendable`.

## How it works

The split follows the rules of [eDIAR](https://github.com/KyuDan1/eDIAR) (arXiv 2611.18529): split a slot only
when the diarizer is saturated, by spherical k-means, into clusters that stay apart and each hold enough speech.
It runs once over the finished meeting rather than in eDIAR's 90 s streaming window, and then merges only pairs of
voices whose source-slot sets are disjoint and whose centroids reach the cosine threshold.
The rules, the defaults and the reasoning behind each: [docs/ALGORITHM.md](docs/ALGORITHM.md).

Mutation score: 91% (53 of 58 mutants killed by [Muter](https://github.com/muter-mutation-testing/muter) 17); every guard and fallback of the algorithm is mutation-checked in CI by a named mutant in [scripts/mutants.sh](scripts/mutants.sh).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
