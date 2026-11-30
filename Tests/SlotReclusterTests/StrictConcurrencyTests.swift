import Foundation
import Testing
import SlotRecluster

/// Compiled under the package's Swift 6 language mode (complete strict concurrency). It uses only the public API, as a
/// client would: an actor-backed embedder, progress collected in an actor, and every value type crossing a task boundary.
/// A public value type losing `Sendable`, or `Embed` gaining a requirement an actor-backed closure cannot meet, fails to
/// compile here (a compile error cannot be a mutant, so this file is the guard).
private actor Model {
    private(set) var calls = 0
    func embed(_ ranges: [Range<Double>]) -> [[Float]] {
        calls += 1
        return ranges.map { _ in [1, 0] }
    }
}

private actor Reports {
    private(set) var stages: [SlotRecluster.Stage] = []
    func add(_ stage: SlotRecluster.Stage) { stages.append(stage) }
}

private func requireSendable<T: Sendable>(_: T.Type) {}

@Suite struct StrictConcurrencyTests {
    @Test func anActorBackedEmbedderRunsAndItsOutcomeCrossesTasks() async throws {
        let model = Model()
        let spans = (0..<4).map { SlotRecluster.Span(slot: 0, start: Double($0) * 7, end: Double($0) * 7 + 6) }
        let outcome = try await Task.detached { () async throws -> SlotRecluster.Outcome in
            try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(batchSize: 2),
                                        embed: { ranges in await model.embed(ranges) })
        }.value
        #expect(outcome.units == 4)
        #expect(await model.calls == 2)
    }

    @Test func progressCanBeForwardedToAnActor() async throws {
        let reports = Reports()
        let spans = [SlotRecluster.Span(slot: 0, start: 0, end: 6)]
        _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(),
                                        embed: { r in r.map { _ in [1, 0] } },
                                        progress: { p in Task { await reports.add(p.stage) } })
        // The forwarding tasks are unstructured: wait on the observable condition, with a bound.
        for _ in 0..<500 where !(await reports.stages.contains(.assembling)) { try await Task.sleep(for: .milliseconds(10)) }
        #expect(await reports.stages.contains(.assembling))
    }

    @Test func thePublicValueTypesAreSendable() {
        requireSendable(SlotRecluster.Settings.self)
        requireSendable(SlotRecluster.Span.self)
        requireSendable(SlotRecluster.Segment.self)
        requireSendable(SlotRecluster.Unit.self)
        requireSendable(SlotRecluster.Outcome.self)
        requireSendable(SlotRecluster.Progress.self)
        requireSendable(SlotRecluster.Stage.self)
    }
}
