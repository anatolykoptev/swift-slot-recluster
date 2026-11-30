// SPDX-License-Identifier: Apache-2.0
//
// SlotRecluster: give the speakers of a slot-limited end-to-end diarizer back their identities.
//
// An end-to-end diarizer with a fixed number of output slots (NVIDIA's Nemotron 3 Diarization has 8) shares a slot between
// several people on a meeting with more people than slots. This module takes the diarizer's timeline (who-speaks-when per
// slot) and a way to embed time ranges of the recording, and splits each slot into the voices its segments fall into.
//
// The split rules are eDIAR's (arXiv 2611.18529; code Apache-2.0, github.com/KyuDan1/eDIAR), which puts WeSpeaker
// ResNet34-LM embeddings and spherical e-means on the same Nemotron head, with no retraining:
//  - slots are split only when the head is saturated. eDIAR's definition (SlotEMeansDiarizer.fit_predict in its
//    emeans_diar/clustering.py): the number of slots with at least 2 s of activity in its 90 s window is the number of slots
//    (`sat_slots = 8`). Here the window is the whole meeting, where 2 s says nothing (one stray slot of a few seconds would
//    switch splitting on for a two-hour meeting), so a slot counts as in use at `minClusterSeconds` AND `minClusterShare`
//    of the meeting's speech, the same bar a cluster must clear (2 s of eDIAR's 90 s window is 2.2 %, its sub-cluster bar 3 %);
//  - an unsaturated meeting's slots are therefore never split: the head's own labelling stands, whatever the embeddings say;
//  - a saturated head's slot is split by spherical k-means into k = 2, 3, ... clusters, as many as satisfy: pairwise cosine
//    between the clusters' centroids below `maxCosine` (eDIAR: 0.6), and every cluster holding at least `minClusterSeconds`
//    (eDIAR: 2 s) and `minClusterShare` (eDIAR: 3 %) of the slot's speech.
// After the split, the pair of clusters with the highest duration-weighted centroid cosine is merged while that cosine is
// `mergeCosine` or more, but every cluster carries the set of source slots it was built from and two clusters whose sets
// intersect are never merged. That same-slot cannot-link is the cross-slot merge rule of eDIAR's offline variant;
// streaming eDIAR disables the cross-slot merge. A person the head gave two different slots still comes back together,
// while an accepted split of one slot cannot be undone through a third voice. In that offline merge eDIAR also refuses
// two groups overlapping in time for more than 12 % of the less active one; that co-activity exclusion is not applied here.
// This runs on EVERY meeting, saturated or not, so an unsaturated meeting keeps its slots as voices only where the embeddings
// say they are different people; it can merge, never split.
// Other differences from eDIAR: it runs once over the whole finished meeting instead of in a 90 s streaming window (whose
// slot-anchored ids drift on long meetings with short turns), so one slot can hold more people than eDIAR's limit of 4 clusters
// (`maxClusters`, default 8); a segment too short to embed takes the label of the nearest embedded segment of its slot; a long
// segment is cut into pieces of at most `maxUnitSeconds`, each embedded on its own.
//
// No model, file or network is touched here: embeddings come from the caller's `Embed` closure, so the whole step runs
// on made-up vectors in a unit test. Foundation and Accelerate only.

import Accelerate
import Foundation

public enum SlotRecluster {
    public struct Settings: Equatable, Sendable {
        /// Clusters of one slot must have pairwise centroid cosine below this for the split to be accepted (eDIAR: 0.6).
        public var maxCosine: Float
        /// Every cluster of an accepted split holds at least this many seconds of the slot's speech (eDIAR: 2 s) ...
        public var minClusterSeconds: Double
        /// ... and at least this share of it (eDIAR: 3 %).
        public var minClusterShare: Double
        /// The most clusters one slot is split into (eDIAR: 4, for its 90 s window).
        public var maxClusters: Int
        /// Clusters whose duration-weighted centroids have a cosine of at least this are merged into one voice (eDIAR: 0.62, with exclusions).
        /// Measured on 27 labelled recordings (16 AMI test meetings and 11 public recordings in English and Russian): centroids of different
        /// speakers on different slots reach 0.585 (188 pairs of slots of 20 s or more), the same speaker on two slots is at
        /// 0.75 and 0.96; 0.7 sits in the gap.
        public var mergeCosine: Float
        /// A segment shorter than this has no embedding of its own.
        public var minUnitSeconds: Double
        /// A longer segment is cut into equal pieces of at most this long.
        public var maxUnitSeconds: Double
        /// The most ranges one call to the `Embed` closure asks for. Fewer, larger calls suit a model with a per-call
        /// cost; smaller ones give `run` more points to notice a cancellation and to report progress. At least 1.
        /// 256 is this package's choice, not eDIAR's.
        public var batchSize: Int

        public init(maxCosine: Float = 0.6, minClusterSeconds: Double = 2, minClusterShare: Double = 0.03,
                    maxClusters: Int = 8, mergeCosine: Float = 0.7, minUnitSeconds: Double = 1.5, maxUnitSeconds: Double = 10,
                    batchSize: Int = 256) {
            self.maxCosine = maxCosine
            self.minClusterSeconds = minClusterSeconds
            self.minClusterShare = minClusterShare
            self.maxClusters = maxClusters
            self.mergeCosine = mergeCosine
            self.minUnitSeconds = minUnitSeconds
            self.maxUnitSeconds = maxUnitSeconds
            self.batchSize = batchSize
        }
    }

    /// One segment of the diarizer's timeline: a slot speaking from `start` to `end` seconds. Spans of one slot must not overlap (`plan` checks it).
    public struct Span: Equatable, Sendable {
        public var slot: Int
        public var start: Double
        public var end: Double
        public init(slot: Int, start: Double, end: Double) { self.slot = slot; self.start = start; self.end = end }
    }

    /// A segment of the answer: `speaker` numbers the voices 0..<speakers by first appearance; `embedding` is that voice's
    /// centroid (a unit vector), empty for a slot with nothing long enough to embed.
    public struct Segment: Equatable, Sendable {
        public var start: Double
        public var end: Double
        public var speaker: Int
        public var embedding: [Float]
    }

    /// One piece of one segment that gets an embedding.
    public struct Unit: Equatable, Sendable {
        public var slot: Int
        public var start: Double
        public var end: Double
        public var seconds: Double { end - start }
    }

    /// Embeds time ranges of the recording, one raw vector per range, in order. `run` calls it serially: one call at a
    /// time, the next only after the previous has returned, each with at most `Settings.batchSize` ranges, from the
    /// task that called `run`. The closure may therefore keep unsynchronised state, or hand the work to an actor.
    /// It is not `@Sendable`, so a closure that captures a non-Sendable model keeps compiling.
    public typealias Embed = ([Range<Double>]) async throws -> [[Float]]

    /// The stages of a run, in the order `run` reports them.
    public enum Stage: Int, Comparable, Sendable {
        /// The pieces to embed are known.
        case planned
        /// Pieces are being embedded.
        case embedding
        /// Slots are being split into voices.
        case clustering
        /// Voices are being merged across slots.
        case merging
        /// The timeline is being cut into segments.
        case assembling
        /// The result is complete and about to be returned.
        case finished

        public static func < (a: Stage, b: Stage) -> Bool { a.rawValue < b.rawValue }
    }

    /// One progress report. `total` is the number of pieces (`plan`'s count) in every report. `completed` is the number
    /// of pieces embedded so far in an `.embedding` report and `total` in `.planned` and `.finished`; the stages between
    /// report 0 when they start. Reports never go backwards: the stage never decreases, and within `.embedding` `completed`
    /// strictly increases up to `total`.
    public struct Progress: Equatable, Sendable {
        public var stage: Stage
        public var completed: Int
        public var total: Int
    }

    /// Receives progress reports, called from the task that called `run`, between the steps of the run.
    public typealias ProgressHandler = (Progress) -> Void

    public struct Outcome: Sendable {
        public var segments: [Segment]
        /// Units embedded, whether the head was saturated (every slot in use, the gate of the split), and the voices found.
        public var units: Int
        public var saturated: Bool
        public var speakers: Int
    }

    public enum SplitError: Error, Equatable {
        case embeddingCount(asked: Int, got: Int)
        /// A vector with a NaN or infinite value, or of another length than the first: the embedder is broken, and
        /// clustering it would give a confident wrong answer.
        case badEmbedding(index: Int)
        /// `slotCount` is not positive.
        case invalidSlotCount(Int)
        /// The span at `index` has a NaN or infinite endpoint (its duration is not finite), or does not end after it starts.
        case invalidSpan(index: Int)
        /// The slot of the span at `index` is outside `0..<slotCount`.
        case slotOutOfRange(index: Int)
        /// The spans at these indices of the input share a slot and overlap in time (nested spans included).
        case overlappingSpans(first: Int, second: Int)
        /// The named `Settings` field is outside its domain.
        case invalidSetting(String)
        /// The settings and spans ask for more than `maxPieces` pieces to embed.
        case tooManyPieces
        /// The pieces of one voice point in opposite directions and their weighted centroid cancels out: it has no
        /// direction to report. The embedder's output cannot be trusted for this recording; keep the diarizer's labels.
        case degenerateCentroid
    }

    /// The most pieces one run embeds. A two-hour meeting has a few thousand.
    public static let maxPieces = 100_000

    /// The checked planning step: validates the settings, `slotCount` and the timeline, then returns the pieces to embed:
    /// every segment of `minUnitSeconds` or more, cut into equal pieces of at most `maxUnitSeconds`. Every check passes
    /// before the `Unit` array is allocated, and `run` calls the embedder only after this succeeds. Spans may come in any order, but spans of
    /// one slot must not overlap (touching is fine); spans of different slots may overlap, that is the diarizer's overlap.
    public static func plan(spans: [Span], slotCount: Int, settings: Settings) throws -> [Unit] {
        let fields: [(name: String, valid: Bool)] = [
            ("maxCosine", settings.maxCosine.isFinite && (-1...1).contains(settings.maxCosine)),
            ("minClusterSeconds", settings.minClusterSeconds.isFinite && settings.minClusterSeconds >= 0),
            ("minClusterShare", settings.minClusterShare.isFinite && (0...1).contains(settings.minClusterShare)),
            ("maxClusters", settings.maxClusters >= 1),
            ("mergeCosine", settings.mergeCosine.isFinite && (-1...1).contains(settings.mergeCosine)),
            ("minUnitSeconds", settings.minUnitSeconds.isFinite && settings.minUnitSeconds >= 0),
            ("maxUnitSeconds", settings.maxUnitSeconds.isFinite && settings.maxUnitSeconds > 0),
            ("batchSize", settings.batchSize >= 1),
        ]
        if let bad = fields.first(where: { !$0.valid }) { throw SplitError.invalidSetting(bad.name) }
        guard slotCount > 0 else { throw SplitError.invalidSlotCount(slotCount) }
        var bySlot: [Int: [Int]] = [:]
        var pieces = 0
        var counts: [Int] = []   // pieces per span, 0 for a span too short to embed
        for (i, span) in spans.enumerated() {
            guard (span.end - span.start).isFinite, span.end > span.start else {
                throw SplitError.invalidSpan(index: i)
            }
            guard span.slot >= 0, span.slot < slotCount else { throw SplitError.slotOutOfRange(index: i) }
            bySlot[span.slot, default: []].append(i)
            let seconds = span.end - span.start
            var n = 0
            if seconds >= settings.minUnitSeconds {
                // Compared as a Double before any Int conversion: a NaN (or an infinity) fails the guard instead of trapping.
                // At least one piece: the quotient underflows to 0 for a huge maximum, and the span still takes one.
                let wanted = max(1, (seconds / settings.maxUnitSeconds).rounded(.up))
                guard wanted <= Double(maxPieces - pieces) else { throw SplitError.tooManyPieces }
                n = Int(max(1, wanted))
                pieces += n
            }
            counts.append(n)
        }
        for indices in bySlot.values {
            let ordered = indices.sorted { (spans[$0].start, spans[$0].end, $0) < (spans[$1].start, spans[$1].end, $1) }
            for (before, after) in zip(ordered, ordered.dropFirst()) where spans[after].start < spans[before].end {
                throw SplitError.overlappingSpans(first: min(before, after), second: max(before, after))
            }
        }
        var out: [Unit] = []
        for (span, n) in zip(spans, counts) where n > 0 {
            let start = span.start
            let end = span.end
            for k in 0..<n {
                out.append(Unit(slot: span.slot, start: start + (end - start) * Double(k) / Double(n),
                                end: start + (end - start) * Double(k + 1) / Double(n)))
            }
        }
        return out
    }

    /// The whole step: the timeline in, the same timeline with speakers as clusters of voice (and a centroid embedding
    /// on every segment of an embedded slot) out. A timeline with nothing long enough to embed comes back with one
    /// speaker per slot and no embeddings.
    /// `slotCount` is the diarizer's number of output slots (8 for Nemotron 3): the head is saturated when that many are in use.
    /// The input is checked by `plan` before the embedder is called; its errors are thrown here too.
    ///
    /// Cancellation is cooperative: `run` checks `Task.checkCancellation()` before and after every embedder call, right
    /// after the report that starts each later stage (and after the last one, `.finished`, just before the `Outcome`
    /// is returned), and at bounded checkpoints inside those stages (once per slot, per k of a split, per merge round
    /// and per span). An embedder that ignores cancellation is therefore not asked for another batch and no `Outcome`
    /// is returned: `CancellationError` is thrown. An error the embedder itself throws propagates unchanged.
    /// `progress`, when given, receives a report as each stage starts and after every embedded batch.
    public static func run(spans: [Span], slotCount: Int, settings: Settings, embed: Embed,
                           progress: ProgressHandler?) async throws -> Outcome {
        let units = try plan(spans: spans, slotCount: slotCount, settings: settings)
        let report = { (stage: Stage, completed: Int) throws in
            progress?(Progress(stage: stage, completed: completed, total: units.count))
            // Every stage after embedding: no work starts, and no result is returned, once the task is cancelled.
            if stage >= .clustering { try Task.checkCancellation() } // checkpoint: after report
        }
        try report(.planned, units.count)
        var vectors: [[Float]] = []
        let batch = settings.batchSize
        var from = 0
        while from < units.count {
            // Compared before the addition: a batch size near Int.max must not overflow.
            let end = batch >= units.count - from ? units.count : from + batch
            let part = units[from..<end]
            let ranges = part.map { $0.start..<$0.end }
            try Task.checkCancellation() // checkpoint: before embed
            let got = try await embed(ranges)
            try Task.checkCancellation() // checkpoint: after embed
            guard got.count == part.count else { throw SplitError.embeddingCount(asked: part.count, got: got.count) }
            vectors += got
            from = end
            try report(.embedding, vectors.count)
        }
        let unit = try unitRows(vectors)
        try report(.clustering, 0)
        let (split, saturated) = try cluster(units: units, unit: unit, slotCount: slotCount, settings: settings)
        try report(.merging, 0)
        let labels = try merge(split, unit: unit, units: units, cosine: settings.mergeCosine)
        try report(.assembling, 0)
        let segments = try assemble(spans: spans, units: units, unit: unit, labels: labels)
        let outcome = Outcome(segments: segments, units: units.count, saturated: saturated, speakers: Set(segments.map(\.speaker)).count)
        try report(.finished, units.count)
        return outcome
    }

    /// `run` without a progress handler: the signature of earlier releases, kept so a reference to it keeps compiling.
    public static func run(spans: [Span], slotCount: Int, settings: Settings, embed: Embed) async throws -> Outcome {
        try await run(spans: spans, slotCount: slotCount, settings: settings, embed: embed, progress: nil)
    }

    /// The embeddings as unit rows, in one pass per row: the width is checked against the first row, the squared norm is
    /// summed in Double (a Float one overflows for large finite values and underflows for small ones), and the row is
    /// scaled by that length. A NaN or an infinity makes the sum non-finite, a zero row makes it zero: neither has a
    /// direction, both are refused. Everything after this works on these rows.
    static func unitRows(_ vectors: [[Float]]) throws -> [[Float]] {
        try vectors.enumerated().map { i, v in
            guard v.count == vectors[0].count else { throw SplitError.badEmbedding(index: i) }
            let squares = squaredNorm(v)
            guard squares.isFinite, squares > 0 else { throw SplitError.badEmbedding(index: i) }
            let length = squares.squareRoot()
            return v.map { Float(Double($0) / length) }
        }
    }

    /// A cluster label per unit (`unit` holds the unit rows of `unitRows`), before the cross-slot merge, and whether the
    /// head was saturated. Without saturation a slot is one cluster. Checks for cancellation once per slot.
    static func cluster(units: [Unit], unit: [[Float]], slotCount: Int, settings: Settings) throws -> (labels: [Int], saturated: Bool) {
        var bySlot: [Int: [Int]] = [:]
        for (i, u) in units.enumerated() { bySlot[u.slot, default: []].append(i) }
        let total = units.reduce(0.0) { $0 + $1.seconds }
        let inUse = bySlot.filter {
            let seconds = $0.value.reduce(0.0) { $0 + units[$1].seconds }
            return seconds >= settings.minClusterSeconds && seconds >= settings.minClusterShare * total
        }.count
        let saturated = inUse >= slotCount
        var labels = [Int](repeating: 0, count: units.count)
        var next = 0
        for slot in bySlot.keys.sorted() {
            try Task.checkCancellation() // checkpoint: slot
            let members = bySlot[slot]!
            var best = [Int](repeating: 0, count: members.count)
            var bestK = 1
            if saturated {
                (best, bestK) = try split(members.map { unit[$0] }, seconds: members.map { units[$0].seconds }, settings: settings)
            }
            for (m, l) in zip(members, best) { labels[m] = next + l }
            next += bestK
        }
        return (labels, saturated)
    }

    /// Merges the two clusters whose duration-weighted centroids have the highest cosine while it is `cosine` or more,
    /// re-computing the merged centroid each time. Every cluster carries the set of source slots it was built from;
    /// a pair whose sets intersect is never eligible, so a split cannot be undone through a third cluster. The labels
    /// come back dense, by first appearance. Checks for cancellation before every round.
    static func merge(_ labels: [Int], unit: [[Float]], units: [Unit], cosine: Float) throws -> [Int] {
        var labels = labels
        var sourceSlots: [Int: Set<Int>] = [:]
        for (i, label) in labels.enumerated() { sourceSlots[label, default: []].insert(units[i].slot) }
        while true {
            try Task.checkCancellation() // checkpoint: merge round
            let ids = Set(labels).sorted()
            guard ids.count > 1 else { break }
            let centres = ids.map { id -> [Float]? in
                let idx = labels.indices.filter { labels[$0] == id }
                let rows = idx.map { unit[$0] }
                return centroid(of: rows, weights: idx.map { units[$0].seconds })
            }
            var best: Float?
            var pair: (Int, Int)?
            for a in 0..<ids.count { for b in (a + 1)..<ids.count {
                let left = sourceSlots[ids[a], default: []]
                let right = sourceSlots[ids[b], default: []]
                if !left.isDisjoint(with: right) { continue }
                // A cluster that cancels out has no direction: it joins nothing (whatever `mergeCosine` is), and `assemble` reports it.
                guard let ca = centres[a], let cb = centres[b] else { continue }
                let c = dot(ca, cb)
                if best == nil || c > best! { best = c; pair = (ids[a], ids[b]) }
            } }
            guard let best, let pair, best >= cosine else { break }
            labels = labels.map { $0 == pair.1 ? pair.0 : $0 }
            var union = sourceSlots[pair.0, default: []]
            union.formUnion(sourceSlots[pair.1, default: []])
            sourceSlots[pair.0] = union
            sourceSlots.removeValue(forKey: pair.1)
        }
        var dense: [Int: Int] = [:]
        return labels.map { l in
            if dense[l] == nil { dense[l] = dense.count }
            return dense[l]!
        }
    }

    /// The largest k (2...maxClusters) whose spherical k-means clusters are all distinct and big enough; 1 when k = 2 is
    /// not. k grows while the split holds and stops at the first k that breaks a rule, like eDIAR's e-means. Checks for
    /// cancellation before every k.
    static func split(_ x: [[Float]], seconds: [Double], settings: Settings) throws -> (labels: [Int], k: Int) {
        var best = [Int](repeating: 0, count: x.count)
        var bestK = 1
        let total = seconds.reduce(0, +)
        var k = 2
        while k <= min(settings.maxClusters, x.count) {
            try Task.checkCancellation() // checkpoint: split k
            let (labels, centres) = sphericalKMeans(x, k: k)
            var secs = [Double](repeating: 0, count: k)
            for (l, s) in zip(labels, seconds) { secs[l] += s }
            guard secs.allSatisfy({ $0 >= settings.minClusterSeconds && $0 >= settings.minClusterShare * total }) else { break }
            var distinct = true
            for a in 0..<k { for b in (a + 1)..<k where dot(centres[a], centres[b]) >= settings.maxCosine { distinct = false } }
            guard distinct else { break }
            (best, bestK) = (labels, k)
            k += 1
        }
        return (best, bestK)
    }

    /// Spherical k-means on unit vectors, deterministic: the first centre is the vector nearest the mean direction, each
    /// next one the vector farthest from the chosen ones; a tie goes to the lower index; an empty cluster keeps its centre.
    static func sphericalKMeans(_ x: [[Float]], k: Int, iterations: Int = 30) -> (labels: [Int], centres: [[Float]]) {
        let mean = normalized(columnSum(x))
        var chosen = [argmax(x.indices) { dot(x[$0], mean) }]
        while chosen.count < k {
            let pool = chosen.map { x[$0] }
            chosen.append(argmax(x.indices.filter { !chosen.contains($0) }) { -nearest(x[$0], pool) })
        }
        var centres = chosen.map { x[$0] }
        var labels = [Int](repeating: 0, count: x.count)
        for round in 0..<iterations {
            let assigned = x.map { v in argmax(centres.indices) { dot(v, centres[$0]) } }
            if round > 0 && assigned == labels { break }
            labels = assigned
            for j in 0..<k {
                let members = x.indices.filter { labels[$0] == j }.map { x[$0] }
                if !members.isEmpty { centres[j] = normalized(columnSum(members)) }
            }
        }
        return (labels, centres)
    }

    /// Segments of the timeline with their speakers. A span is cut where its pieces change label; a span with no embedded
    /// piece takes the nearest embedded unit of its slot; a slot with no embedded unit stays one speaker. Checks for
    /// cancellation before every span.
    static func assemble(spans: [Span], units: [Unit], unit: [[Float]], labels: [Int]) throws -> [Segment] {
        var members: [Int: [Int]] = [:]
        for (i, l) in labels.enumerated() { members[l, default: []].append(i) }
        var centroids: [Int: [Float]] = [:]
        for (l, idx) in members {
            guard let c = centroid(of: idx.map { unit[$0] }, weights: idx.map { units[$0].seconds }) else {
                throw SplitError.degenerateCentroid
            }
            centroids[l] = c
        }
        var raw: [(start: Double, end: Double, label: Int)] = []
        var spare: [Int: Int] = [:]   // slot -> label for a slot with no embedded unit
        let spareBase = (labels.max() ?? -1) + 1
        for span in spans {
            try Task.checkCancellation() // checkpoint: span
            let inside = units.indices.filter { units[$0].slot == span.slot && units[$0].start >= span.start - 1e-9 && units[$0].end <= span.end + 1e-9 }
            if inside.isEmpty {
                let probe = Unit(slot: span.slot, start: span.start, end: span.end)
                let near = units.indices.filter { units[$0].slot == span.slot }
                    .min(by: { gap(units[$0], probe) < gap(units[$1], probe) })
                if let j = near {
                    raw.append((span.start, span.end, labels[j]))
                } else {
                    let id = spare[span.slot] ?? spareBase + spare.count
                    spare[span.slot] = id
                    raw.append((span.start, span.end, id))
                }
                continue
            }
            var runStart = span.start
            for (k, i) in inside.enumerated() {
                let last = k == inside.count - 1
                if last || labels[inside[k + 1]] != labels[i] {
                    raw.append((runStart, last ? span.end : units[i].end, labels[i]))
                    runStart = last ? span.end : units[i].end
                }
            }
        }
        var number: [Int: Int] = [:]   // label -> speaker, by first appearance
        return raw.map { r in
            if number[r.label] == nil { number[r.label] = number.count }
            return Segment(start: r.start, end: r.end, speaker: number[r.label]!, embedding: centroids[r.label] ?? [])
        }
    }

    /// Seconds between two ranges, 0 when they touch or overlap.
    static func gap(_ a: Unit, _ b: Unit) -> Double { max(0, max(a.start - b.end, b.start - a.end)) }

    static func dot(_ a: [Float], _ b: [Float]) -> Float {
        var d: Float = 0
        vDSP_dotpr(a, 1, b, 1, &d, vDSP_Length(min(a.count, b.count)))
        return d
    }

    /// The first index with the greatest score (a tie goes to the lower index).
    static func argmax<S: Sequence>(_ indices: S, _ score: (Int) -> Float) -> Int where S.Element == Int {
        var best = -1
        var bestScore = -Float.infinity
        for i in indices {
            let s = score(i)
            if best < 0 || s > bestScore { best = i; bestScore = s }
        }
        return best
    }

    /// The largest cosine similarity between `v` and any of `others`.
    static func nearest(_ v: [Float], _ others: [[Float]]) -> Float { others.map { dot(v, $0) }.max() ?? -1 }

    static func columnSum(_ x: [[Float]]) -> [Float] {
        guard let width = x.first?.count else { return [] }
        var sum = [Float](repeating: 0, count: width)
        for v in x { for i in 0..<width { sum[i] += v[i] } }
        return sum
    }

    /// The squared Euclidean norm of `v`, summed in Double: infinite or NaN when `v` holds an infinity or a NaN.
    static func squaredNorm(_ v: [Float]) -> Double {
        var squares = 0.0
        for x in v { squares += Double(x) * Double(x) }
        return squares
    }

    /// `v` scaled to unit length in Double; a zero vector stays zero.
    static func normalized(_ v: [Float]) -> [Float] {
        let length = squaredNorm(v).squareRoot()
        return length > 0 ? v.map { Float(Double($0) / length) } : v
    }

    /// A centroid at or below this share of the total weight is a cancellation (rows of unit length add up to at most
    /// the total weight), its direction is rounding noise. Float rows that are exact opposites cancel to about 1e-7.
    static let cancellation = 1e-6

    /// The mean of the unit-length rows weighted by seconds, as a unit-length vector; nil when the weighted sum cancels out.
    static func centroid(of rows: [[Float]], weights: [Double]) -> [Float]? {
        guard let width = rows.first?.count, width > 0 else { return [] }
        var sum = [Double](repeating: 0, count: width)
        for (n, u) in rows.enumerated() {
            for i in 0..<width { sum[i] += Double(u[i]) * weights[n] }
        }
        var total = 0.0
        for x in sum { total += x * x }
        total = total.squareRoot()
        guard total > cancellation * weights.reduce(0, +) else { return nil }
        return sum.map { Float($0 / total) }
    }
}
