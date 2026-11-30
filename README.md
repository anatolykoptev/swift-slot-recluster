# SlotRecluster

Give back the speakers of a meeting to an end-to-end diarizer that has run out of output slots.

End-to-end diarizers such as NVIDIA's Nemotron 3 Diarization (Sortformer) answer with a fixed number of
speaker slots, 8 in Nemotron's case. On a meeting with 12 or 14 people, several people share one slot and
come out as one "speaker". SlotRecluster takes the diarizer's timeline and a speaker-embedding function
and splits each shared slot into the voices it actually holds. It also merges a person the diarizer
gave two slots back into one voice.

- Pure Swift, Foundation and Accelerate only. No model, file or network access inside the package:
  you pass the embedder as a closure, so any model works (WeSpeaker, pyannote, ECAPA, your own).
- Deterministic: the same timeline and embeddings always give the same answer.
- Fast: about 3 s of embedding for a 100-minute meeting on an M-series Mac, no GPU.
- Built for [OxSay](https://github.com/anatolykoptev/ox-say), on-device meeting notes for macOS, and used in its diarization engine.

## Results

Speaker clusters and DER (pyannote.metrics, collar 0.25 s) with Nemotron 3 Diarization as the diarizer and
pyannote community-1 WeSpeaker embeddings, before and after SlotRecluster:

| recording | real speakers | clusters | DER |
|---|---:|---|---|
| Russian public meeting, 59 min | 12 | 8 → 12 | 14.1 → 3.0 |
| Russian public meeting, 65 min | 14 | 8 → 14 | 25.5 → 10.0 |
| UK Parliament committee, 48 min | 9 | 8 → 9 | 4.7 → 3.7 |
| UK Parliament committee, 60 min | 10 | 8 → 10 | 12.9 → 3.6 |
| Russian podcast | 3 | 4 → 3 | 17.1 → 11.6 |
| Russian two-speaker recording | 2 | 3 → 2 | 12.1 → 10.9 |

The other 21 labelled recordings, including all 16 AMI test meetings, come out identical to the digit:
a meeting that fits the slots is never split.

## How it works

The split follows the rules of [eDIAR](https://github.com/KyuDan1/eDIAR) (arXiv 2611.18529):

1. A slot counts as in use when it holds at least 2 s and 3 % of the meeting's speech. Slots are split only
   when every slot is in use, i.e. the diarizer is saturated.
2. Each segment of 1.5 s or more is embedded, in pieces of at most 10 s.
3. A slot is split by spherical k-means into as many clusters as stay apart: centroid cosine below 0.6,
   every cluster at least 2 s and 3 % of the slot's speech, up to 8 clusters per slot.
4. Across slots, clusters whose centroids reach a cosine of 0.7 are one voice.
5. A segment too short to embed takes the label of the nearest embedded piece of its slot.

Differences from eDIAR: one pass over the whole finished meeting instead of a 90 s streaming window, up to 8
clusters per slot instead of 4, and the cross-slot merge in step 4. Every threshold is a field of
`SlotRecluster.Settings`.

## Usage

```swift
// Package.swift
.package(url: "https://github.com/anatolykoptev/swift-slot-recluster.git", from: "0.1.0"),
```

```swift
import SlotRecluster

// The diarizer's timeline: which slot speaks when (seconds, non-overlapping).
let spans: [SlotRecluster.Span] = diarizerSegments.map {
    .init(slot: $0.speakerIndex, start: $0.start, end: $0.end)
}

// Your embedder: one vector per time range of the recording, all the same length.
let embed: SlotRecluster.Embed = { ranges in
    try await speakerModel.embeddings(for: ranges)
}

let outcome = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(), embed: embed)
for segment in outcome.segments {
    print(segment.start, segment.end, "speaker \(segment.speaker)")  // segment.embedding: the voice's centroid
}
```

`run` throws `SplitError.badEmbedding` when the embedder returns a NaN, an infinity or vectors of different
lengths, so a broken model never becomes a confident wrong answer; fall back to the diarizer's own labels
in that case.

## Requirements

macOS 14 or later, Swift 6.0 or later.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
