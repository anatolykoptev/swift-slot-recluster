import Foundation
import Testing
@testable import SlotRecluster

/// A made-up recording: segments of known speakers on known slots, and an embedder that returns the speaker's own
/// direction (plus a little deterministic noise) for any range inside one of the segments. No model is involved, so
/// what these tests see is the rule, not an engine.
private struct Meeting {
    struct Seg { var slot: Int; var start: Double; var end: Double; var speaker: Int }
    var segs: [Seg]
    let dim = 24

    var spans: [SlotRecluster.Span] {
        segs.map { .init(slot: $0.slot, start: $0.start, end: $0.end) }
    }

    func direction(_ speaker: Int) -> [Float] {
        var v = [Float](repeating: 0, count: dim)
        v[speaker % dim] = 1
        return v
    }

    func speaker(at t: Double) -> Int? { segs.first { $0.start <= t && t < $0.end }?.speaker }

    var embed: SlotRecluster.Embed {
        { ranges in
            ranges.enumerated().map { n, r in
                var v = direction(speaker(at: (r.lowerBound + r.upperBound) / 2)!)
                for i in 0..<dim { v[i] += 0.03 * Float(sin(Double(n * 31 + i * 7))) }   // reproducible noise
                return v
            }
        }
    }

    /// The true speakers of the segments an output segment lies in (midpoint).
    func truth(of s: SlotRecluster.Segment) -> Int { speaker(at: (s.start + s.end) / 2)! }
}

/// `n` back-to-back 6 s segments for speaker `who` on `slot`, from `start`.
private func turns(_ slot: Int, _ who: Int, from start: Double, count n: Int = 4) -> [Meeting.Seg] {
    (0..<n).map { .init(slot: slot, start: start + Double($0) * 7, end: start + Double($0) * 7 + 6, speaker: who) }
}

/// What a diarization says about a meeting: the speakers it found, and how many of the true speakers each of them mixes.
private func report(_ m: Meeting, _ out: SlotRecluster.Outcome) -> (speakers: Int, mixed: Int) {
    var truths: [Int: Set<Int>] = [:]
    for s in out.segments { truths[s.speaker, default: []].insert(m.truth(of: s)) }
    return (truths.count, truths.values.filter { $0.count > 1 }.count)
}

/// A tiny deterministic generator for the property tests. It lives in the test target only; the library has no PRNG.
private struct Lcg {
    private var state: UInt64

    init(seed: UInt64) { self.state = seed }

    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state
    }

    mutating func int(_ upper: Int) -> Int { Int(next() % UInt64(upper)) }

    mutating func value(from lower: Double, to upper: Double) -> Double {
        lower + (upper - lower) * Double(next() >> 11) / 9007199254740992.0
    }
}

/// A non-overlapping, time-ordered synthetic timeline with short, medium and long spans. The seed fixes every choice.
private func generatedMeeting(seed: UInt64) -> Meeting {
    var random = Lcg(seed: seed)
    var segs: [Meeting.Seg] = []
    var t = 0.0
    for _ in 0..<48 {
        let duration: Double
        switch random.int(6) {
        case 0: duration = random.value(from: 0.4, to: 1.4)   // too short to embed
        case 1, 2: duration = random.value(from: 2, to: 6)
        default: duration = random.value(from: 8, to: 18)     // long enough to be cut into pieces
        }
        let end = t + duration
        let slot = random.int(8)
        let speaker = random.int(10)
        segs.append(.init(slot: slot, start: t, end: end, speaker: speaker))
        t = end + random.value(from: 0.2, to: 1.5)
    }
    return Meeting(segs: segs)
}

/// Asserts that output segments partition every input span exactly: ordered pieces, no gaps, no overlaps, no time lost.
private func expectExactTimeCoverage(spans: [SlotRecluster.Span], segments: [SlotRecluster.Segment]) {
    let tolerance = 1e-6
    var used = Set<Int>()
    for span in spans {
        let covering = segments.enumerated().filter {
            min($0.element.end, span.end) - max($0.element.start, span.start) > tolerance
        }
        #expect(!covering.isEmpty)
        var cursor = span.start
        for (index, segment) in covering {
            used.insert(index)
            #expect(segment.start >= span.start - tolerance)
            #expect(segment.end <= span.end + tolerance)
            #expect(abs(segment.start - cursor) < tolerance * 10)
            #expect(segment.end > segment.start)
            cursor = segment.end
        }
        #expect(abs(cursor - span.end) < tolerance * 10)
    }
    #expect(used.count == segments.count)

    let inputSeconds = spans.reduce(0.0) { $0 + $1.end - $1.start }
    let outputSeconds = segments.reduce(0.0) { $0 + $1.end - $1.start }
    #expect(abs(inputSeconds - outputSeconds) < tolerance * 100)
    let ordered = segments.sorted { $0.start == $1.start ? $0.end < $1.end : $0.start < $1.start }
    for (before, after) in zip(ordered, ordered.dropFirst()) {
        #expect(after.start >= before.end - tolerance)
    }
}

@Suite struct SlotReclusterTests {
    /// Twelve voices on eight slots: slots 0-3 are shared by two people each, slots 4-7 hold one. The head is saturated
    /// (all eight slots in use), so the shared slots are split and no output speaker mixes two people. This is the
    /// "more than 8 voices are not collapsed into 8" case, the one a unit test of the timeline cannot see.
    /// Mutation: SlotRecluster.split, `while k <= ...` -> `while false` (or SlotRecluster.Settings() with maxClusters 1) -> RED (8 speakers, 4 mixed).
    @Test func moreThanEightVoicesAreNotCollapsedIntoEight() async throws {
        var segs: [Meeting.Seg] = []
        for slot in 0..<4 {
            segs += turns(slot, slot, from: Double(slot) * 40)
            segs += turns(slot, 8 + slot, from: 400 + Double(slot) * 40)
        }
        for slot in 4..<8 { segs += turns(slot, slot, from: Double(slot) * 40) }
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(out.saturated)
        let r = report(m, out)
        #expect(r.speakers == 12)
        #expect(r.mixed == 0)
    }

    /// A slot with five people in it (a real 14-speaker meeting has one): the split goes past eDIAR's 4 clusters.
    @Test func aSlotSharedByFivePeopleIsSplitIntoFive() async throws {
        var segs: [Meeting.Seg] = []
        for who in 0..<5 { segs += turns(0, who, from: Double(who) * 40) }
        for slot in 1..<8 { segs += turns(slot, 10 + slot, from: 300 + Double(slot) * 40) }
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        let r = report(m, out)
        #expect(r.speakers == 12)
        #expect(r.mixed == 0)
    }

    /// The head is not saturated (six slots): a slot is never split, even one that holds two clearly different voices.
    /// That is eDIAR's gate and the no-regression guarantee for meetings that fit the slots (AMI-sized ones). Labels can
    /// still change in such a meeting, but only by merging (see the merge tests below), never by splitting.
    /// Mutation: SlotRecluster.cluster, `if saturated {` -> `if true {` -> RED (the shared slot is split, 7 speakers).
    @Test func aMeetingThatFitsTheSlotsIsNotSplit() async throws {
        var segs = turns(0, 0, from: 0) + turns(0, 1, from: 40)   // two people share slot 0
        for slot in 1..<6 { segs += turns(slot, 10 + slot, from: 100 + Double(slot) * 40) }
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(!out.saturated)
        #expect(report(m, out).speakers == 6)
    }

    /// One voice's small embedding variation still lets k-means form two groups, but their centroids are nearly the
    /// same direction (cosine well above 0.6), so the distinctness rule refuses the split. This tests `split` directly:
    /// a run-level assertion can hide the damage because the merge joins the two near-identical groups again.
    /// Mutation: SlotRecluster.split, delete the `distinct` guard -> RED (`k` becomes 2).
    @Test func aSlotOfOnePersonIsNotSplit() throws {
        let x: [[Float]] = [5, -5].map { degrees in
            let radians = Double(degrees) * Double.pi / 180
            return SlotRecluster.normalized([Float(cos(radians)), Float(sin(radians))])
        }
        let (_, k) = try SlotRecluster.split(x, seconds: [Double](repeating: 6, count: x.count), settings: SlotRecluster.Settings())
        #expect(k == 1)
    }

    /// A voice that holds under 3 % of its slot (or under 2 s) is not a cluster of its own, whatever its embedding says.
    /// Mutation: SlotRecluster.split, delete the `minClusterShare` clause of the guard -> RED (the 3-segment voice is split off).
    @Test func aVoiceUnderThreePercentOfItsSlotStaysInIt() async throws {
        var segs = turns(0, 0, from: 0, count: 40)            // 240 s
        segs += turns(0, 1, from: 300, count: 1)              // 6 s = 2.4 % of the slot
        for slot in 1..<8 { segs += turns(slot, 10 + slot, from: 400 + Double(slot) * 40) }
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(out.saturated)
        #expect(report(m, out).speakers == 8)
    }

    /// A voice under 2 s is not a cluster of its own even when it is a large share of a short slot: 1.8 s of a 25.8 s
    /// slot is 7 %, so only the seconds clause of the size rule refuses it.
    /// Mutation: SlotRecluster.split, delete the `minClusterSeconds` clause of the guard -> RED (the 1.8 s voice is split off).
    @Test func aVoiceUnderTwoSecondsStaysInItsSlotEvenAsALargeShare() async throws {
        var segs = turns(0, 0, from: 0)                                                 // 24 s
        segs.append(.init(slot: 0, start: 100, end: 101.8, speaker: 1))                 // 1.8 s, 7 % of the slot
        for slot in 1..<8 { segs += turns(slot, 10 + slot, from: 200 + Double(slot) * 40) }
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(out.saturated)
        #expect(report(m, out).speakers == 8)
    }

    /// A slot is in use only at `minClusterSeconds` of speech: a 1.6 s slot is 3.2 % of a 49.6 s meeting, enough by
    /// share alone, but it does not count, so seven slots in use do not saturate an eight-slot head.
    /// Mutation: SlotRecluster.cluster, drop `seconds >= settings.minClusterSeconds &&` -> RED (saturated, 9 speakers).
    @Test func aSlotUnderTwoSecondsDoesNotCountAsInUse() async throws {
        var segs = turns(0, 0, from: 0, count: 1) + turns(0, 1, from: 40, count: 1)   // two people share slot 0
        for slot in 1..<7 { segs += turns(slot, 10 + slot, from: 100 + Double(slot) * 40, count: 1) }
        segs.append(.init(slot: 7, start: 500, end: 501.6, speaker: 20))              // 1.6 s: embedded, but under 2 s
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(!out.saturated)
        #expect(report(m, out).speakers == 8)
    }

    /// A segment under 1.5 s is not embedded; it takes the label of the nearest embedded unit of its own slot in time,
    /// not of a unit of another slot that happens to be closer.
    @Test func aShortSegmentTakesTheNearestUnitOfItsOwnSlot() async throws {
        var segs = turns(0, 0, from: 0, count: 3) + turns(0, 1, from: 40, count: 3)   // slot 0: person 0, then person 1
        segs.append(.init(slot: 0, start: 24.5, end: 25.3, speaker: 0))               // 0.8 s: after person 0's last turn
        segs.append(.init(slot: 5, start: 25.4, end: 30, speaker: 5))                 // another slot, closer in time
        for slot in 1..<8 where slot != 5 { segs += turns(slot, 10 + slot, from: 100 + Double(slot) * 40) }
        segs += turns(5, 5, from: 400)
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        let short = try #require(out.segments.first { abs($0.start - 24.5) < 1e-6 })
        let before = try #require(out.segments.first { abs($0.end - 6) < 1e-6 })   // person 0's first turn
        #expect(short.speaker == before.speaker)
    }

    /// Every output segment of an embedded slot carries its speaker's centroid embedding, a unit vector, and the
    /// same one on every segment of the speaker: ParseDiarization's Decide reads it for the cosine join. It must not
    /// vanish on a meeting that fits the slots (the 2026-10-30 probe judged an embedding join on such files).
    @Test func everySegmentCarriesItsSpeakersCentroidEvenWhenNothingIsSplit() async throws {
        let m = Meeting(segs: (0..<3).flatMap { turns($0, $0, from: Double($0) * 40) })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(!out.saturated)
        var bySpeaker: [Int: [Float]] = [:]
        for s in out.segments {
            #expect(s.embedding.count == m.dim)
            #expect(abs(SlotRecluster.dot(s.embedding, s.embedding) - 1) < 1e-4)
            if let seen = bySpeaker[s.speaker] { #expect(seen == s.embedding) }
            bySpeaker[s.speaker] = s.embedding
        }
        #expect(bySpeaker.count == 3)
    }

    /// Spans with nothing long enough to embed come back as one speaker per slot, with no embedding and no call to the
    /// embedder.
    @Test func nothingLongEnoughToEmbedIsOneSpeakerPerSlot() async throws {
        let spans: [SlotRecluster.Span] = [.init(slot: 2, start: 0, end: 1), .init(slot: 5, start: 2, end: 2.9), .init(slot: 2, start: 4, end: 4.8)]
        let out = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: { _ in Issue.record("embedder called"); return [] })
        #expect(out.units == 0)
        #expect(out.speakers == 2)
        #expect(out.segments.allSatisfy { $0.embedding.isEmpty })
        #expect(out.segments.map { [$0.start, $0.end] } == [[0, 1], [2, 2.9], [4, 4.8]])
    }

    /// A slot with nothing long enough to embed gets a voice of its own, apart from the voices of embedded slots.
    /// Mutation: SlotRecluster.assemble, `spareBase = (labels.max() ?? -1) + 1` -> `0` -> RED (it shares speaker 0 with slot 0).
    @Test func aSlotWithNothingToEmbedIsNotMistakenForAnEmbeddedSpeaker() async throws {
        let m = Meeting(segs: [.init(slot: 0, start: 0, end: 10, speaker: 0), .init(slot: 1, start: 20, end: 20.9, speaker: 1)])
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(out.units == 1)
        #expect(out.speakers == 2)
        #expect(out.segments[0].speaker != out.segments[1].speaker)
        #expect(out.segments[1].embedding.isEmpty)
    }

    @Test func anEmbedderThatAnswersWithTheWrongCountIsAnError() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10)]
        await #expect(throws: SlotRecluster.SplitError.embeddingCount(asked: 1, got: 0)) {
            _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: { _ in [] })
        }
    }

    /// Too many vectors is as wrong as too few: the extra ones would be paired with nothing.
    /// Mutation: SlotRecluster.run, `guard got.count == part.count` -> `>=` -> RED (no error is thrown).
    @Test func anEmbedderThatAnswersWithTooManyVectorsIsAnError() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10)]
        await #expect(throws: SlotRecluster.SplitError.embeddingCount(asked: 1, got: 2)) {
            _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: { _ in [[1, 0], [0, 1]] })
        }
    }

    @Test func aLongSegmentIsEmbeddedInPiecesOfAtMostTenSeconds() throws {
        let units = try SlotRecluster.plan(spans: [.init(slot: 3, start: 0, end: 25), .init(slot: 3, start: 30, end: 31.49)],
                                           slotCount: 8, settings: SlotRecluster.Settings())
        #expect(units.count == 3)   // 25 s -> 3 pieces of 8.33 s; 1.49 s is too short
        #expect(units.allSatisfy { $0.seconds <= 10 && $0.slot == 3 })
        #expect(abs(units[0].end - units[1].start) < 1e-9 && abs(units[2].end - 25) < 1e-9)
    }

    /// The k-means primitive on a hand-checkable case: three vectors near 0 degrees and three near 90 degrees.
    @Test func sphericalKMeansSeparatesTwoDirections() {
        let x: [[Float]] = [[1, 0.1], [1, -0.1], [1, 0.05], [0.05, 1], [-0.1, 1], [0.1, 1]].map { SlotRecluster.normalized($0) }
        let (labels, centres) = SlotRecluster.sphericalKMeans(x, k: 2)
        #expect(labels == [0, 0, 0, 1, 1, 1])
        #expect(SlotRecluster.dot(centres[0], centres[1]) < 0.2)
    }

    /// Spherical k-means keeps reassigning until the assignment is stable: on points at 10, 55, 60, 95, 140 and 165 degrees
    /// the first assignment is [1, 0, 0, 0, 0, 0] and it takes two more rounds to settle on [1, 1, 1, 0, 0, 0].
    /// Mutation: SlotRecluster.sphericalKMeans, `round > 0 && assigned == labels` -> `||` (or `!=`) -> RED (labels stop at [1, 0, 0, 0, 0, 0]).
    @Test func sphericalKMeansIteratesUntilTheAssignmentIsStable() {
        let x: [[Float]] = [10, 55, 60, 95, 140, 165].map { degrees in
            let radians = Double(degrees) * Double.pi / 180
            return [Float(cos(radians)), Float(sin(radians))]
        }
        let (labels, _) = SlotRecluster.sphericalKMeans(x, k: 2)
        // Membership, not cluster ids: {10, 55, 60} degrees against {95, 140, 165}.
        #expect(labels[0] == labels[1] && labels[1] == labels[2])
        #expect(labels[3] == labels[4] && labels[4] == labels[5])
        #expect(labels[0] != labels[3])
    }

    /// A tie in the farthest-point seeding goes to the lower index, so the result is deterministic: from the first centre
    /// (1, 0) the vectors (0, 1) and (0, -1) are equally far, and (0, 1) is chosen, which leaves (0, -1) with the first centre.
    /// Mutation: SlotRecluster.argmax, `s > bestScore` -> `>=` -> RED (the later vector is taken, labels [0, 0, 1]).
    @Test func sphericalKMeansBreaksSeedTiesTowardTheLowerIndex() {
        let x: [[Float]] = [[1, 0], [0, 1], [0, -1]]
        let (labels, _) = SlotRecluster.sphericalKMeans(x, k: 2)
        #expect(labels[0] == labels[2])
        #expect(labels[0] != labels[1])
    }

    /// The cap on clusters per slot is the caller's: three well-separated voices (0, 120 and 240 degrees) split into three
    /// with the default cap and into two when `maxClusters` is 2. Without the cap the split would keep going.
    /// Mutation: SlotRecluster.split, bound `min(settings.maxClusters, x.count)` -> `x.count` -> RED (k becomes 3 under a cap of 2).
    @Test func theCallersClusterCapBoundsTheSplit() throws {
        let x: [[Float]] = [0, 120, 240].flatMap { degrees -> [[Float]] in
            let radians = Double(degrees) * Double.pi / 180
            return (0..<3).map { _ in [Float(cos(radians)), Float(sin(radians))] }
        }
        let seconds = [Double](repeating: 6, count: x.count)
        let uncapped = try SlotRecluster.split(x, seconds: seconds, settings: SlotRecluster.Settings())
        let capped = try SlotRecluster.split(x, seconds: seconds, settings: SlotRecluster.Settings(maxClusters: 2))
        #expect(uncapped.k == 3)
        #expect(capped.k == 2)
    }

    /// A long segment is cut into pieces and each piece is labelled on its own: one segment of 20 s whose first half is one
    /// person and whose second half is another comes back as two segments, cut where the voice changes.
    /// Mutation: SlotRecluster.assemble, the label-change test `!=` -> `==` (or the `slot ==` filter of `inside` -> `!=`) -> RED (one segment).
    @Test func aSegmentWhoseHalvesAreTwoPeopleIsCutWhereTheVoiceChanges() async throws {
        var segs: [Meeting.Seg] = [.init(slot: 0, start: 0, end: 20, speaker: 0)]
        for slot in 1..<8 { segs += turns(slot, 10 + slot, from: 100 + Double(slot) * 40) }
        let m = Meeting(segs: segs)
        let embed: SlotRecluster.Embed = { ranges in
            ranges.map { r in
                if r.upperBound <= 20 { return m.direction(r.lowerBound < 10 ? 0 : 1) }   // the 20 s segment: two voices
                return m.direction(m.speaker(at: (r.lowerBound + r.upperBound) / 2)!)
            }
        }
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: embed)
        #expect(out.saturated)
        let first = try #require(out.segments.first { abs($0.start - 0) < 1e-6 })
        let second = try #require(out.segments.first { abs($0.start - 10) < 1e-6 })
        #expect(abs(first.end - 10) < 1e-6)
        #expect(abs(second.end - 20) < 1e-6)
        #expect(first.speaker != second.speaker)
        #expect(out.speakers == 9)
    }

    /// One person the head gave two slots (a false split, like the 319 s second slot of a three-person podcast) is one
    /// voice again, while two different people on two slots stay two. The head is NOT saturated here (five slots): the
    /// merge does not depend on the split's gate.
    /// Mutation: SlotRecluster.cluster, return `labels` instead of `merge(labels, ...)` -> RED (4 speakers).
    @Test func aPersonWithTwoSlotsIsOneVoiceAgain() async throws {
        var segs = turns(0, 0, from: 0, count: 8) + turns(1, 0, from: 100, count: 3)   // person 0 on slots 0 and 1
        segs += turns(2, 1, from: 200) + turns(3, 2, from: 300) + turns(4, 3, from: 400)
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(!out.saturated)
        let r = report(m, out)
        #expect(r.speakers == 4)
        #expect(r.mixed == 0)
        let first = try #require(out.segments.first { abs($0.start - 0) < 1e-6 })
        let second = try #require(out.segments.first { abs($0.start - 100) < 1e-6 })
        #expect(first.speaker == second.speaker)
    }

    /// Two voices split out of one slot must not be joined again through a third voice. C = 25° sits on slot 0;
    /// A = 0° and B = 55° share slot 1 (cosine 0.574, so the split is accepted), with the same speech weight as C.
    /// C is labelled before the siblings, so the A-C merge survives under C's label: only carrying the union of
    /// source slots forward keeps B out of that merged voice.
    /// Mutation: SlotRecluster.merge, delete the source-slot intersection refusal -> RED (A and B become one voice).
    /// Mutation: SlotRecluster.merge, stop unioning source slots on a merge -> RED (A and B become one voice).
    @Test func aMergeCannotRejoinClustersSplitFromTheSameSlot() async throws {
        func direction(for speaker: Int) -> [Float] {
            var v = [Float](repeating: 0, count: 9)
            switch speaker {
            case 0:
                v[0] = 1   // A: 0°
            case 1:
                v[0] = Float(cos(55.0 * Double.pi / 180.0))   // B: 55°
                v[1] = Float(sin(55.0 * Double.pi / 180.0))
            case 2:
                v[0] = Float(cos(25.0 * Double.pi / 180.0))   // C: 25°
                v[1] = Float(sin(25.0 * Double.pi / 180.0))
            default:
                v[speaker] = 1   // six orthogonal filler voices on slots 2...7
            }
            return v
        }

        var segs = turns(0, 2, from: 0) + turns(1, 0, from: 40) + turns(1, 1, from: 80)
        for filler in 0..<6 { segs += turns(filler + 2, filler + 3, from: 120 + Double(filler) * 40) }
        let spans = segs.map { SlotRecluster.Span(slot: $0.slot, start: $0.start, end: $0.end) }
        let embed: SlotRecluster.Embed = { ranges in
            ranges.map { r in
                let mid = (r.lowerBound + r.upperBound) / 2
                let speaker = segs.first { $0.start <= mid && mid < $0.end }!.speaker
                return direction(for: speaker)
            }
        }

        let out = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: embed)
        #expect(out.saturated)
        let c = try #require(out.segments.first { abs($0.start - 0) < 1e-6 })
        let a = try #require(out.segments.first { abs($0.start - 40) < 1e-6 })
        let b = try #require(out.segments.first { abs($0.start - 80) < 1e-6 })
        #expect(a.speaker == c.speaker)
        #expect(a.speaker != b.speaker)
        #expect(out.speakers == 8)
    }

    /// The merge is by cosine of the centroids: orthogonal voices are never merged, however many slots they share out.
    @Test func differentPeopleOnDifferentSlotsAreNeverMerged() async throws {
        let m = Meeting(segs: (0..<7).flatMap { turns($0, $0, from: Double($0) * 40) })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(report(m, out).speakers == 7)
    }

    /// Two DIFFERENT real people on two slots of a meeting that fits the slots are not merged, even when their voices
    /// are alike (cosine 0.5, the high end of what different speakers reach): the merge is by cosine of the centroids and
    /// stops at 0.7. Mutation: Settings.mergeCosine default 0.7 -> 0.4 -> RED (the two alike voices become one).
    @Test func twoAlikeButDifferentPeopleOnTwoSlotsStayTwo() async throws {
        struct Alike {
            let segs: [Meeting.Seg]
            func embed(_ ranges: [Range<Double>]) -> [[Float]] {
                ranges.map { r in
                    let who = segs.first { $0.start <= (r.lowerBound + r.upperBound) / 2 && (r.lowerBound + r.upperBound) / 2 < $0.end }!.speaker
                    // person 0 = (1, 0); person 1 = (0.5, 0.866): unit vectors, cosine 0.5
                    return who == 0 ? [1, 0, 0] : [0.5, 0.866, 0]
                }
            }
        }
        let segs = turns(0, 0, from: 0) + turns(1, 1, from: 100)
        let a = Alike(segs: segs)
        let out = try await SlotRecluster.run(spans: segs.map { .init(slot: $0.slot, start: $0.start, end: $0.end) }, slotCount: 8,
                                              settings: SlotRecluster.Settings(), embed: { a.embed($0) })
        #expect(!out.saturated)
        #expect(out.speakers == 2)
    }

    /// One stray slot of a few seconds on a long meeting does not saturate the head: eDIAR counts a slot in use at 2 s of
    /// its 90 s window; over a whole meeting the same bar is 3 % of the speech as well. Seven real slots plus a 6 s one
    /// on a long recording: not saturated, so the slot that holds two people is not split.
    /// Mutation: SlotRecluster.cluster, drop `&& seconds >= settings.minClusterShare * total` -> RED (saturated, 9 speakers).
    @Test func aStraySlotOfFewSecondsDoesNotSaturateTheHead() async throws {
        var segs = turns(0, 0, from: 0, count: 30) + turns(0, 1, from: 300, count: 30)   // two people on slot 0
        for slot in 1..<7 { segs += turns(slot, 10 + slot, from: 600 + Double(slot) * 200, count: 30) }
        segs += turns(7, 20, from: 2000, count: 1)                                       // 6 s on the eighth slot
        let m = Meeting(segs: segs.sorted { $0.start < $1.start })
        let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
        #expect(!out.saturated)
        #expect(report(m, out).speakers == 8)   // slot 0 stays one voice: 6 slots of one person + slot 0 + the stray one
    }

    /// Property over three fixed seeds: whatever the clustering decisions are, the output partitions the input time
    /// exactly. Ordered sub-segments meet at their boundaries; no time is duplicated, lost or invented.
    @Test func generatedMeetingsCoverTheirInputTimeExactly() async throws {
        for seed: UInt64 in [11, 29, 57] {
            let m = generatedMeeting(seed: seed)
            let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: m.embed)
            expectExactTimeCoverage(spans: m.spans, segments: out.segments)
        }
    }

    /// Property over three fixed seeds: speaker ids are dense from zero, and every output segment of a slot that
    /// produced embedded units carries a non-empty finite centroid of unit length, the same one on every segment of
    /// that voice. The slots come from `SlotRecluster.plan(spans:slotCount:settings:)`, the library's own eligibility rule, so the test cannot pass by dropping every centroid.
    @Test func generatedMeetingsHaveDenseSpeakersAndUnitCentroids() async throws {
        for seed: UInt64 in [11, 29, 57] {
            let m = generatedMeeting(seed: seed)
            let settings = SlotRecluster.Settings()
            let out = try await SlotRecluster.run(spans: m.spans, slotCount: 8, settings: settings, embed: m.embed)
            let ids = Set(out.segments.map(\.speaker)).sorted()
            #expect(ids == Array(0..<out.speakers))
            let embedded = try SlotRecluster.plan(spans: m.spans, slotCount: 8, settings: settings)
            #expect(!embedded.isEmpty)
            let embeddedSlots = Set(embedded.map(\.slot))
            var centroids: [Int: [Float]] = [:]
            for segment in out.segments {
                let midpoint = (segment.start + segment.end) / 2
                let source = try #require(m.spans.first { $0.start <= midpoint && midpoint < $0.end })
                guard embeddedSlots.contains(source.slot) else { continue }
                #expect(!segment.embedding.isEmpty)
                let finite = segment.embedding.allSatisfy { $0.isFinite }
                #expect(finite)
                let norm = segment.embedding.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
                #expect(abs(norm - 1) < 1e-4)
                if let seen = centroids[segment.speaker] { #expect(seen == segment.embedding) }
                centroids[segment.speaker] = segment.embedding
            }
        }
    }

    /// An empty vector has a zero norm. Mutation: SlotRecluster.unitRows, `squares > 0` -> `>= 0` -> RED (no error is thrown).
    @Test func emptyEmbeddingsAreRefusedEvenWhenEveryVectorIsEmpty() async {
        // Every vector has the length of the first (0), so only the emptiness check can see it.
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10), .init(slot: 0, start: 20, end: 30)]
        await #expect(throws: SlotRecluster.SplitError.badEmbedding(index: 0)) {
            _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: { ranges in ranges.map { _ in [] } })
        }
    }

    /// An embedder that returns a NaN, an infinity or a vector of another length is an error, not an input: clustering it
    /// would give a confident wrong answer.
    @Test func unusableEmbeddingsAreRefused() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10), .init(slot: 0, start: 20, end: 30)]
        for bad in [[[1, 0], [.nan, 0]], [[1, 0], [.infinity, 0]], [[1, 0], [1, 0, 0]], [[1, 0], []]] as [[[Float]]] {
            await #expect(throws: SlotRecluster.SplitError.badEmbedding(index: 1)) {
                _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: SlotRecluster.Settings(), embed: { _ in bad })
            }
        }
    }
}

/// Counts the calls an embedder gets, so a test can say that an invalid request never reached it.
private final class Calls: @unchecked Sendable { var count = 0 }

private func unreachedEmbedder(_ calls: Calls) -> SlotRecluster.Embed {
    { ranges in calls.count += 1; return ranges.map { _ in [1, 0] } }
}

/// The timeline and settings are checked before anything is embedded.
@Suite struct InputValidationTests {
    private func refuses(_ error: SlotRecluster.SplitError, spans: [SlotRecluster.Span], slotCount: Int = 8,
                         settings: SlotRecluster.Settings = .init(), sourceLocation: SourceLocation = #_sourceLocation) async {
        let calls = Calls()
        await #expect(throws: error, sourceLocation: sourceLocation) {
            _ = try await SlotRecluster.run(spans: spans, slotCount: slotCount, settings: settings, embed: unreachedEmbedder(calls))
        }
        #expect(calls.count == 0, "the embedder was called", sourceLocation: sourceLocation)
    }

    /// Mutation: SlotRecluster.plan, `guard slotCount > 0` -> true -> RED (no error is thrown).
    @Test func aSlotCountOfZeroOrLessIsRefused() async {
        for count in [0, -1] {
            await refuses(.invalidSlotCount(count), spans: [.init(slot: 0, start: 0, end: 10)], slotCount: count)
        }
    }

    /// An out-of-range slot used to count towards saturation and replace a real eighth slot.
    /// Mutation: SlotRecluster.plan, `span.slot < slotCount` -> `<=` -> RED (the slot 8 span is accepted).
    @Test func aSlotAboveTheLastIsRefused() async {
        var spans: [SlotRecluster.Span] = (0..<7).map { .init(slot: $0, start: Double($0) * 20, end: Double($0) * 20 + 10) }
        spans.append(.init(slot: 8, start: 200, end: 210))
        await refuses(.slotOutOfRange(index: 7), spans: spans)
        await refuses(.slotOutOfRange(index: 0), spans: [.init(slot: 12, start: 0, end: 10)])
    }

    /// Mutation: SlotRecluster.plan, `span.slot >= 0` -> true -> RED (the negative slot is accepted).
    @Test func aNegativeSlotIsRefused() async {
        await refuses(.slotOutOfRange(index: 1), spans: [.init(slot: 0, start: 0, end: 10), .init(slot: -1, start: 20, end: 30)])
    }

    /// Mutation: SlotRecluster.plan, drop `(span.end - span.start).isFinite, ` -> RED (the infinite endpoint reaches the piece count instead).
    @Test func nonFiniteEndpointsAreRefused() async {
        let bad: [(Double, Double)] = [(0, .infinity), (-.infinity, 5), (0, .nan), (.nan, 5), (.infinity, .infinity)]
        for (start, end) in bad {
            await refuses(.invalidSpan(index: 1), spans: [.init(slot: 0, start: 0, end: 10), .init(slot: 1, start: start, end: end)])
        }
    }

    /// The endpoints are finite but the duration is not.
    @Test func aDurationThatOverflowsIsRefused() async {
        await refuses(.invalidSpan(index: 0), spans: [.init(slot: 0, start: -1.7e308, end: 1.7e308)])
    }

    /// Mutation: SlotRecluster.plan, `span.end > span.start` -> `>=` or `true` -> RED (no error for an empty or backwards span).
    @Test func emptyAndBackwardsSpansAreRefused() async {
        await refuses(.invalidSpan(index: 0), spans: [.init(slot: 0, start: 5, end: 5)])
        await refuses(.invalidSpan(index: 0), spans: [.init(slot: 0, start: 9, end: 3)])
    }

    /// A span nested inside another of the same slot would claim the outer span's pieces in assembly.
    /// Mutation: SlotRecluster.plan, the overlap test -> `false` -> RED (no error is thrown).
    @Test func nestedAndOverlappingSpansOfOneSlotAreRefused() async {
        await refuses(.overlappingSpans(first: 0, second: 1), spans: [.init(slot: 2, start: 0, end: 30), .init(slot: 2, start: 10, end: 20)])
        await refuses(.overlappingSpans(first: 0, second: 2),
                      spans: [.init(slot: 2, start: 0, end: 20), .init(slot: 3, start: 5, end: 15), .init(slot: 2, start: 19, end: 40)])
        // Given out of order, the same pair is named by its input positions.
        await refuses(.overlappingSpans(first: 0, second: 1), spans: [.init(slot: 2, start: 25, end: 40), .init(slot: 2, start: 0, end: 30)])
    }

    /// Spans of different slots overlap in time when two people talk at once; spans of one slot that only touch are fine,
    /// and spans given out of order are not an error.
    /// Mutation: SlotRecluster.plan, `spans[after].start < spans[before].end` -> `<=` -> RED (touching spans are refused).
    @Test func disjointSpansAreAcceptedInAnyOrder() async throws {
        let spans: [SlotRecluster.Span] = [.init(slot: 1, start: 30, end: 40), .init(slot: 0, start: 20, end: 30),
                                           .init(slot: 1, start: 20, end: 30), .init(slot: 0, start: 0, end: 20)]
        let m = Meeting(segs: spans.map { .init(slot: $0.slot, start: $0.start, end: $0.end, speaker: $0.slot) })
        let out = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(), embed: m.embed)
        #expect(out.units == 5)
        #expect(out.segments.count == 4)   // slots 0 and 1 overlap in time between 20 s and 30 s: two people talking at once
        #expect(out.segments.reduce(0.0) { $0 + $1.end - $1.start } == 50)
    }

    /// Mutation: SlotRecluster.plan, `guard wanted <= Double(maxPieces - pieces)` -> twice that -> RED (the 100001 pieces are planned).
    @Test func moreThanTheMostPiecesIsRefused() async throws {
        let settings = SlotRecluster.Settings(maxUnitSeconds: 1)
        let limit = Double(SlotRecluster.maxPieces)
        await refuses(.tooManyPieces, spans: [.init(slot: 0, start: 0, end: limit + 1)], settings: settings)
        // The total over all spans counts, not each span alone.
        await refuses(.tooManyPieces, spans: [.init(slot: 0, start: 0, end: limit), .init(slot: 1, start: 0, end: 1.5)], settings: settings)
        let ok = try SlotRecluster.plan(spans: [.init(slot: 0, start: 0, end: limit)], slotCount: 8, settings: settings)
        #expect(ok.count == SlotRecluster.maxPieces)
    }

    /// A tiny positive maximum asks for an impractical number of pieces; a zero or infinite one used to trap or cut nothing.
    @Test func zeroAndTinyMaximumUnitLengthsAreRefused() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10)]
        await refuses(.invalidSetting("maxUnitSeconds"), spans: spans, settings: .init(maxUnitSeconds: 0))
        await refuses(.tooManyPieces, spans: spans, settings: .init(maxUnitSeconds: 1e-9))
        await refuses(.tooManyPieces, spans: spans, settings: .init(maxUnitSeconds: 1e-320))
    }

    /// With `minUnitSeconds` 0 and a huge maximum the quotient underflows to 0: the span still takes one piece, also
    /// when the budget is spent.
    /// Mutation: SlotRecluster.plan, `max(1, ...)` around the piece count -> dropped -> RED (the 100001st span is planned).
    @Test func aSpanCountsAtLeastOnePieceAgainstTheBudget() async throws {
        let settings = SlotRecluster.Settings(minUnitSeconds: 0, maxUnitSeconds: 1.7e308)
        func span(_ i: Int) -> SlotRecluster.Span { .init(slot: 0, start: Double(i) * 1e-20, end: Double(i) * 1e-20 + 1e-21) }
        let full = (0..<SlotRecluster.maxPieces).map(span)
        #expect(try SlotRecluster.plan(spans: full, slotCount: 8, settings: settings).count == SlotRecluster.maxPieces)
        // `plan`, not `run`: a mutant that plans the extra span must fail here rather than cluster 100001 pieces.
        #expect(throws: SlotRecluster.SplitError.tooManyPieces) {
            _ = try SlotRecluster.plan(spans: full + [span(SlotRecluster.maxPieces)], slotCount: 8, settings: settings)
        }
    }

    /// One row per field of `Settings`; the mutant for a field drops that field's row.
    /// Mutation: SlotRecluster.plan, each row of `fields` -> `true` -> RED (the field's bad value is accepted).
    @Test func settingsOutsideTheirDomainAreRefusedBeforeEmbedding() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10)]
        typealias S = SlotRecluster.Settings
        let cases: [(String, S)] = [
            ("maxCosine", S(maxCosine: .nan)), ("maxCosine", S(maxCosine: 1.5)), ("maxCosine", S(maxCosine: -2)),
            ("minClusterSeconds", S(minClusterSeconds: -1)), ("minClusterSeconds", S(minClusterSeconds: .nan)),
            ("minClusterShare", S(minClusterShare: -0.1)), ("minClusterShare", S(minClusterShare: 2)),
            ("maxClusters", S(maxClusters: 0)), ("maxClusters", S(maxClusters: -3)),
            ("mergeCosine", S(mergeCosine: .nan)), ("mergeCosine", S(mergeCosine: 1.01)),
            ("minUnitSeconds", S(minUnitSeconds: -1)), ("minUnitSeconds", S(minUnitSeconds: .nan)),
            ("maxUnitSeconds", S(maxUnitSeconds: -1)), ("maxUnitSeconds", S(maxUnitSeconds: .nan)), ("maxUnitSeconds", S(maxUnitSeconds: .infinity)),
            ("batchSize", S(batchSize: 0)), ("batchSize", S(batchSize: -5)),
        ]
        for (field, settings) in cases {
            await refuses(.invalidSetting(field), spans: spans, settings: settings)
        }
    }

    @Test func theDefaultSettingsAreInsideTheirDomains() throws {
        _ = try SlotRecluster.plan(spans: [.init(slot: 0, start: 0, end: 10)], slotCount: 8, settings: .init())
    }
}

/// An embedder's rows are normalised once, in Double, and a row without a direction is refused.
@Suite struct NormalisationTests {
    private func run(_ rows: [[Float]], spans: [SlotRecluster.Span]? = nil) async throws -> SlotRecluster.Outcome {
        let spans = spans ?? rows.indices.map { SlotRecluster.Span(slot: 0, start: Double($0) * 20, end: Double($0) * 20 + 10) }
        return try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(), embed: { ranges in
            ranges.indices.map { rows[$0] }
        })
    }

    /// A crop the embedder could not embed comes back as zeros: it has no direction and would tie in every assignment.
    /// Mutation: SlotRecluster.unitRows, `squares > 0` -> `>= 0` -> RED (the zero row is accepted).
    @Test func aZeroRowIsRefused() async {
        await #expect(throws: SlotRecluster.SplitError.badEmbedding(index: 1)) { _ = try await run([[1, 0, 0], [0, 0, 0], [0, 1, 0]]) }
        await #expect(throws: SlotRecluster.SplitError.badEmbedding(index: 0)) { _ = try await run([[0, 0], [0, 0]]) }
    }

    /// Mutation: SlotRecluster.squaredNorm, `squares += Double(x) * Double(x)` -> `Double(x * x)` -> RED (Float squares overflow to zero rows and
    /// underflow to a zero norm).
    @Test func extremeFiniteMagnitudesKeepTheirDirection() async throws {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10), .init(slot: 1, start: 20, end: 30)]
        for scale: Float in [3e38, 1e30, 1e-30, 1e-44] {
            let out = try await run([[scale, 0, 0], [0, scale, 0]], spans: spans)
            #expect(out.speakers == 2)
            for (segment, axis) in zip(out.segments, [0, 1]) {
                let norm = segment.embedding.reduce(0.0) { $0 + Double($1) * Double($1) }.squareRoot()
                #expect(abs(norm - 1) < 1e-6, "scale \(scale)")
                #expect(abs(segment.embedding[axis] - 1) < 1e-6, "scale \(scale)")
            }
        }
    }

    /// Opposite rows of one voice add up to nothing: there is no centroid to report, and `run` says so rather than
    /// returning a zero vector as a unit one. Near-opposite rows, whose sum is rounding noise, say the same.
    /// Mutation: SlotRecluster.centroid, `guard total > cancellation * weights.reduce(0, +)` -> `total > 0` -> RED (the near-opposite pair gets a centroid).
    @Test func aCentroidThatCancelsOutIsAnErrorNotAZeroVector() async {
        await #expect(throws: SlotRecluster.SplitError.degenerateCentroid) { _ = try await run([[1, 0], [-1, 0]]) }
        await #expect(throws: SlotRecluster.SplitError.degenerateCentroid) { _ = try await run([[1, 0], [-1, 1e-8]]) }
    }

    /// A cancelled cluster has no direction, so it joins nothing: with `mergeCosine` 0 a zero stand-in would score 0 against
    /// the other slot's voice, merge into it and hide the cancellation.
    /// Mutation: SlotRecluster.merge, `guard let ca = centres[a], let cb = centres[b] else { continue }` -> zero stand-ins -> RED (no error).
    @Test func aCancelledClusterIsNeverMergedAway() async {
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 10), .init(slot: 0, start: 20, end: 30), .init(slot: 1, start: 40, end: 50)]
        await #expect(throws: SlotRecluster.SplitError.degenerateCentroid) {
            _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(mergeCosine: 0), embed: { ranges in
                ranges.indices.map { [[1, 0], [-1, 0], [0, 1]][$0] }
            })
        }
    }

    /// A voice with a real mean direction is fine even when its rows are far apart.
    @Test func rowsThatOnlyPartlyCancelStillHaveACentroid() async throws {
        let out = try await run([[1, 0], [-0.8, 0.6]])
        let c = try #require(out.segments.first?.embedding)
        let squaredLength: Double = c.reduce(0.0) { (sum: Double, x: Float) -> Double in sum + Double(x) * Double(x) }
        #expect(abs(squaredLength - 1) < 1e-6)
    }
}

/// docs/ALGORITHM.md publishes the defaults; this keeps that table in step with `Settings.init`, the one source.
@Test func theDefaultsTableMatchesSettings() throws {
    let doc = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("docs/ALGORITHM.md")
    let text = try String(contentsOf: doc, encoding: .utf8)
    var table: [String: Double] = [:]
    for line in text.split(separator: "\n") where line.hasPrefix("| `") {
        let cells = line.split(separator: "|").map { $0.trimmingCharacters(in: .whitespaces) }
        guard cells.count >= 2 else { continue }
        let name = cells[0].trimmingCharacters(in: CharacterSet(charactersIn: "`"))
        var value = cells[1]
        var scale = 1.0
        if value.hasSuffix("%") { value = String(value.dropLast()).trimmingCharacters(in: .whitespaces); scale = 0.01 }
        if value.hasSuffix(" s") { value = String(value.dropLast(2)) }
        table[name] = try #require(Double(value)) * scale
    }
    let s = SlotRecluster.Settings()
    let expected: [String: Double] = [
        "maxCosine": Double(s.maxCosine), "minClusterSeconds": s.minClusterSeconds, "minClusterShare": s.minClusterShare,
        "maxClusters": Double(s.maxClusters), "mergeCosine": Double(s.mergeCosine), "minUnitSeconds": s.minUnitSeconds,
        "maxUnitSeconds": s.maxUnitSeconds, "batchSize": Double(s.batchSize),
    ]
    #expect(Set(table.keys) == Set(expected.keys))
    for (name, value) in expected {
        let got = try #require(table[name])
        #expect(abs(got - value) < 1e-6, "\(name): docs say \(got), Settings says \(value)")
    }
}
