import Foundation
import Testing
import SlotRecluster

/// Compiled under the package's Swift 6 language mode (complete strict concurrency). It uses only the public API, as a
/// client would. Each case proves one thing, and a compile error cannot be a mutant, so this file is the guard:
///  - an actor-backed embedder, and an `Outcome` crossing a task boundary: the result types stay `Sendable`;
///  - an embedder closure capturing a plain mutable class (the shape of a Core ML model wrapper), called from a
///    non-isolated async context: `Embed` and `ProgressHandler` must not become `@Sendable`, which the actor case
///    alone would not notice because an actor reference is `Sendable`;
///  - the four-argument `run` of earlier releases still exists as a function reference.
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

/// A stand-in for an embedding model: a non-Sendable class with mutable state.
private final class PlainModel {
    var calls = 0
    func embed(_ ranges: [Range<Double>]) -> [[Float]] {
        calls += 1
        return ranges.map { _ in [1, 0] }
    }
}

private func runWithAPlainModel() async throws -> Int {
    let model = PlainModel()
    var stages = 0
    let spans = [SlotRecluster.Span(slot: 0, start: 0, end: 6)]
    _ = try await SlotRecluster.run(spans: spans, slotCount: 8, settings: .init(),
                                    embed: { ranges in model.embed(ranges) },
                                    progress: { _ in stages += 1 })
    return model.calls + stages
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

    @Test func anEmbedderCapturingANonSendableModelRunsFromANonIsolatedContext() async throws {
        let total = try await runWithAPlainModel()
        #expect(total == 1 + 6)   // one embedder call, six reports (planned, embedding, three stages, finished)
    }

    @Test func theFourArgumentRunIsStillAFunctionReference() async throws {
        let run: ([SlotRecluster.Span], Int, SlotRecluster.Settings, @escaping SlotRecluster.Embed) async throws -> SlotRecluster.Outcome
            = SlotRecluster.run
        let out = try await run([.init(slot: 0, start: 0, end: 6)], 8, .init(), { r in r.map { _ in [1, 0] } })
        #expect(out.units == 1)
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
