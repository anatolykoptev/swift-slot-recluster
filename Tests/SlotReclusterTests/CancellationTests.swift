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

private enum Trigger { case never, beforeStart, embedderCall(Int), stage(SlotRecluster.Stage), report(SlotRecluster.Stage, completed: Int) }

/// Runs `spans` in its own task, cancels it at `trigger` and returns the outcome and the log. The embedder ignores
/// cancellation and answers every time, which is the case the issue is about; `row` is what it answers with.
private func run(_ trigger: Trigger, spans: [SlotRecluster.Span] = sixPieces, batchSize: Int = 2,
                 row: [Float] = [1, 0.1]) async -> (result: Result<SlotRecluster.Outcome, Error>, log: Log) {
    let log = Log()
    let task = Task { () throws -> SlotRecluster.Outcome in
        if case .beforeStart = trigger { while !Task.isCancelled { await Task.yield() } }
        return try await SlotRecluster.run(
            spans: spans, slotCount: 8, settings: .init(batchSize: batchSize),
            embed: { ranges in
                let call = log.batch(ranges.count)
                if case .embedderCall(let n) = trigger, n == call { cancelCurrentTask() }
                return ranges.map { _ in row }
            },
            progress: { p in
                log.report(p)
                switch trigger {
                case .stage(let s) where s == p.stage: cancelCurrentTask()
                case .report(let s, let c) where s == p.stage && c == p.completed: cancelCurrentTask()
                default: break
                }
            })
    }
    if case .beforeStart = trigger { task.cancel() }
    return (await task.result, log)
}

private func wasCancelled<T>(_ result: Result<T, Error>) -> Bool {
    if case .failure(let error) = result { return error is CancellationError }
    return false
}

/// Runs `body` in a task that is already cancelled: a function with a checkpoint throws, one without returns.
private func cancelledTaskThrows<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async -> Bool {
    let task = Task { () throws -> T in
        while !Task.isCancelled { await Task.yield() }
        return try body()
    }
    task.cancel()
    return wasCancelled(await task.result)
}

@Suite struct CancellationTests {
    /// Mutation: SlotRecluster.run, the check before the embedder call -> removed -> RED (one batch is requested).
    @Test func aRunCancelledBeforeItStartsAsksForNoBatch() async {
        let (result, log) = await run(.beforeStart)
        #expect(wasCancelled(result))
        #expect(log.batches.isEmpty)
    }

    /// Cancelled from the progress report after the first of three batches: the embedder is not asked again.
    /// Mutation: SlotRecluster.run, the check before the embedder call -> removed -> RED (a second batch is requested).
    @Test func aRunCancelledBetweenBatchesAsksForNoMore() async {
        let (result, log) = await run(.report(.embedding, completed: 2))
        #expect(wasCancelled(result))
        #expect(log.batches == [2])
    }

    /// Cancelling inside the first call stops the run: an embedder that ignores cancellation is not asked again.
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

    /// A cancelled run reports CancellationError, not the validation error of the answer it no longer wants.
    /// Mutation: SlotRecluster.run, the check after the embedder call -> removed -> RED (badEmbedding is thrown).
    @Test func aCancelledRunDoesNotValidateTheLastAnswer() async {
        let (result, _) = await run(.embedderCall(1), batchSize: 256, row: [0, 0])
        #expect(wasCancelled(result))
    }

    /// Cancelled at the start report of a stage, a run does no work of that stage and starts no later one. The timeline
    /// is empty so that no checkpoint inside a stage can be the one that stops it.
    /// Mutation: SlotRecluster.run, the check after each stage report -> removed -> RED (the next stage starts).
    @Test func aRunCancelledAtAStageStartStartsNoWork() async {
        let next: [(SlotRecluster.Stage, SlotRecluster.Stage)] = [(.clustering, .merging), (.merging, .assembling), (.assembling, .finished)]
        for (stage, after) in next {
            let (result, log) = await run(.stage(stage), spans: [])
            #expect(wasCancelled(result), "cancelled at \(stage)")
            #expect(!log.stages.contains(after), "\(after) started after cancel at \(stage)")
        }
    }

    /// The last report is the last checkpoint: cancelled there, no result is returned.
    /// Mutation: SlotRecluster.run, the check after the `.finished` report -> removed -> RED (an Outcome is returned).
    @Test func aRunCancelledJustBeforeItReturnsReturnsNoResult() async {
        let (result, _) = await run(.stage(.finished))
        #expect(wasCancelled(result))
    }

    private let units: [SlotRecluster.Unit] = [.init(slot: 0, start: 0, end: 6), .init(slot: 0, start: 7, end: 13)]
    private let rows: [[Float]] = [[1, 0], [1, 0]]

    /// Mutation: SlotRecluster.cluster, the per-slot check -> removed -> RED (the step returns).
    @Test func aClusterStepInACancelledTaskThrows() async {
        let (units, rows) = (units, rows)
        let thrown = await cancelledTaskThrows { try SlotRecluster.cluster(units: units, unit: rows, slotCount: 8, settings: .init()).saturated }
        #expect(thrown)
    }

    /// Mutation: SlotRecluster.merge, the per-round check -> removed -> RED (the step returns).
    @Test func aMergeStepInACancelledTaskThrows() async {
        let (units, rows) = (units, rows)
        let thrown = await cancelledTaskThrows { try SlotRecluster.merge([0, 0], unit: rows, units: units, cosine: 0.7) }
        #expect(thrown)
    }

    /// Mutation: SlotRecluster.assemble, the per-span check -> removed -> RED (the step returns).
    @Test func anAssembleStepInACancelledTaskThrows() async {
        let (units, rows) = (units, rows)
        let spans: [SlotRecluster.Span] = [.init(slot: 0, start: 0, end: 6), .init(slot: 0, start: 7, end: 13)]
        let thrown = await cancelledTaskThrows { try SlotRecluster.assemble(spans: spans, units: units, unit: rows, labels: [0, 0]) }
        #expect(thrown)
    }

    /// Mutation: SlotRecluster.split, the per-k check -> removed -> RED (the split returns).
    @Test func aSplitInACancelledTaskThrows() async {
        let x: [[Float]] = [[1, 0], [1, 0.05], [0, 1], [0.05, 1]]
        let thrown = await cancelledTaskThrows { try SlotRecluster.split(x, seconds: [6, 6, 6, 6], settings: .init()).k }
        #expect(thrown)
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

    /// The oracle is the literal list: planned, the embedded count after each batch, each later stage as it starts, finished.
    /// Mutation: SlotRecluster.run, `report(.embedding, vectors.count)` -> `part.count` -> RED (2, 2, 2).
    /// Mutation: SlotRecluster.run, `report(.planned, ...)` -> removed -> RED.
    @Test func progressReportsEachStageInOrderAndEmbeddedCountsUp() async throws {
        let (result, log) = await run(.never)
        _ = try result.get()
        let expected = [p(.planned, 6), p(.embedding, 2), p(.embedding, 4), p(.embedding, 6),
                        p(.clustering, 0), p(.merging, 0), p(.assembling, 0), p(.finished, 6)]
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

    /// An empty timeline: with the validation removed `run` returns an empty outcome instead of looping on a zero batch.
    /// Mutation: SlotRecluster.plan, the `batchSize` row -> `true` -> RED (no error is thrown).
    @Test func aBatchSizeBelowOneIsRefused() async {
        for size in [0, -5] {
            await #expect(throws: SlotRecluster.SplitError.invalidSetting("batchSize")) {
                _ = try await SlotRecluster.run(spans: [], slotCount: 8, settings: .init(batchSize: size),
                                                embed: { r in r.map { _ in [1, 0] } })
            }
        }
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
