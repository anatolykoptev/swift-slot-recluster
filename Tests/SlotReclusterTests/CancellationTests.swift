import Foundation
import Testing
@testable import SlotRecluster

/// What one run saw: the embedder's batch sizes and the progress reports, in order. A class so the embedder and
/// progress closures can record into it; the run is serial, and tests read it after the task has finished.
private final class Log: @unchecked Sendable {
    private let lock = NSLock()
    private var _batches: [Int] = []
    private var _reports: [SlotRecluster.Progress] = []
    var batches: [Int] { lock.withLock { _batches } }
    var reports: [SlotRecluster.Progress] { lock.withLock { _reports } }
    var stages: [SlotRecluster.Stage] { reports.map(\.stage) }
    func batch(_ n: Int) -> Int { lock.withLock { _batches.append(n); return _batches.count } }
    func report(_ p: SlotRecluster.Progress) { lock.withLock { _reports.append(p) } }
}

/// Six 6 s spans of one slot: six pieces to embed, one voice.
private let sixPieces: [SlotRecluster.Span] = (0..<6).map { .init(slot: 0, start: Double($0) * 7, end: Double($0) * 7 + 6) }

private func cancelCurrentTask() { withUnsafeCurrentTask { $0?.cancel() } }

private enum Trigger { case never, beforeStart, embedderCall(Int), stage(SlotRecluster.Stage) }

/// Runs `sixPieces` in its own task, cancels it at `trigger` and returns the outcome and the log. The embedder ignores
/// cancellation and answers every time, which is the case the issue is about.
private func run(_ trigger: Trigger, batchSize: Int = 2) async -> (result: Result<SlotRecluster.Outcome, Error>, log: Log) {
    let log = Log()
    let task = Task { () throws -> SlotRecluster.Outcome in
        if case .beforeStart = trigger { while !Task.isCancelled { await Task.yield() } }
        return try await SlotRecluster.run(
            spans: sixPieces, slotCount: 8, settings: .init(batchSize: batchSize),
            embed: { ranges in
                let call = log.batch(ranges.count)
                if case .embedderCall(let n) = trigger, n == call { cancelCurrentTask() }
                return ranges.map { _ in [1, 0.1] }
            },
            progress: { p in
                log.report(p)
                if case .stage(let s) = trigger, s == p.stage { cancelCurrentTask() }
            })
    }
    if case .beforeStart = trigger { task.cancel() }
    return (await task.result, log)
}

private func wasCancelled(_ result: Result<SlotRecluster.Outcome, Error>) -> Bool {
    if case .failure(let error) = result { return error is CancellationError }
    return false
}

@Suite struct CancellationTests {
    /// Mutation: SlotRecluster.run, the check before the embedder call -> removed -> RED (one batch is requested).
    @Test func aRunCancelledBeforeItStartsAsksForNoBatch() async {
        let (result, log) = await run(.beforeStart)
        #expect(wasCancelled(result))
        #expect(log.batches.isEmpty)
    }

    /// With three batches, cancelling inside the first call stops the run: an embedder that ignores cancellation is not
    /// asked again.
    @Test func noBatchIsRequestedAfterACancelledCall() async {
        let (result, log) = await run(.embedderCall(1))
        #expect(wasCancelled(result))
        #expect(log.batches == [2])
    }

    /// Cancelled during the only (last) call: the result of that call is not used and no later stage starts.
    /// Mutation: SlotRecluster.run, the check after the embedder call -> removed -> RED (clustering starts).
    @Test func aRunCancelledDuringTheLastBatchStartsNoLaterStage() async {
        let (result, log) = await run(.embedderCall(1), batchSize: 256)
        #expect(wasCancelled(result))
        #expect(log.batches == [6])
        #expect(!log.stages.contains(.clustering))
    }

    /// Mutation: SlotRecluster.cluster, the per-slot check -> removed -> RED (merging starts).
    @Test func aRunCancelledWhileClusteringStartsNoMerge() async {
        let (result, log) = await run(.stage(.clustering))
        #expect(wasCancelled(result))
        #expect(!log.stages.contains(.merging))
    }

    /// Mutation: SlotRecluster.merge, the per-round check -> removed -> RED (assembling starts).
    @Test func aRunCancelledWhileMergingStartsNoAssembly() async {
        let (result, log) = await run(.stage(.merging))
        #expect(wasCancelled(result))
        #expect(!log.stages.contains(.assembling))
    }

    /// Mutation: SlotRecluster.assemble, the per-span check -> removed -> RED (an Outcome is returned).
    @Test func aRunCancelledWhileAssemblingReturnsNoResult() async {
        let (result, _) = await run(.stage(.assembling))
        #expect(wasCancelled(result))
    }

    /// Mutation: SlotRecluster.split, the per-k check -> removed -> RED (the split returns).
    @Test func aSplitInACancelledTaskThrows() async {
        let x: [[Float]] = [[1, 0], [1, 0.05], [0, 1], [0.05, 1]]
        let task = Task { () throws -> Int in
            while !Task.isCancelled { await Task.yield() }
            return try SlotRecluster.split(x, seconds: [6, 6, 6, 6], settings: .init()).k
        }
        task.cancel()
        let result = await task.result
        var cancelled = false
        if case .failure(let error) = result { cancelled = error is CancellationError }
        #expect(cancelled)
    }

    @Test func anUncancelledRunCompletes() async throws {
        let (result, _) = await run(.never)
        let outcome = try result.get()
        #expect(outcome.units == 6)
        #expect(outcome.speakers == 1)
    }
}

@Suite struct ProgressTests {
    private func p(_ stage: SlotRecluster.Stage, _ completed: Int) -> SlotRecluster.Progress {
        .init(stage: stage, completed: completed, total: 6)
    }

    /// The oracle is the literal list: planned, the embedded count after each batch, then each later stage as it starts.
    /// Mutation: SlotRecluster.run, `report(.embedding, vectors.count)` -> `part.count` -> RED (2, 2, 2).
    /// Mutation: SlotRecluster.run, `report(.planned, ...)` -> removed -> RED.
    @Test func progressReportsEachStageInOrderAndEmbeddedCountsUp() async throws {
        let (result, log) = await run(.never)
        _ = try result.get()
        let expected = [p(.planned, 6), p(.embedding, 2), p(.embedding, 4), p(.embedding, 6),
                        p(.clustering, 0), p(.merging, 0), p(.assembling, 0)]
        #expect(log.reports == expected)
    }

    /// Mutation: SlotRecluster.run, `let batch = settings.batchSize` -> `256` -> RED (one call of 6).
    @Test func batchSizeSetsTheRangesPerEmbedderCall() async throws {
        let (_, small) = await run(.never, batchSize: 2)
        #expect(small.batches == [2, 2, 2])
        let (_, uneven) = await run(.never, batchSize: 4)
        #expect(uneven.batches == [4, 2])
        let (_, byDefault) = await run(.never, batchSize: SlotRecluster.Settings().batchSize)
        #expect(byDefault.batches == [6])
    }

    @Test func aHugeBatchSizeIsOneCallNotAnOverflow() async throws {
        let (result, log) = await run(.never, batchSize: Int.max)
        _ = try result.get()
        #expect(log.batches == [6])
    }

    @Test func runWithoutAProgressHandlerStillWorks() async throws {
        let out = try await SlotRecluster.run(spans: sixPieces, slotCount: 8, settings: .init(),
                                              embed: { r in r.map { _ in [1, 0] } })
        #expect(out.units == 6)
    }
}
