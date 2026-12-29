#if MLX
    import AVFoundation
    import Darwin
    import Foundation
    import MLX
    import Synchronization
    import Testing

    @testable import AnySoundIsolator

    /// The names of the threads that released a ``ReleaseMark``.
    private final class ThreadLog: Sendable {
        let names = Mutex<[String?]>([])
    }

    /// An object that records the thread that releases it.
    private final class ReleaseMark: Sendable {
        private let log: ThreadLog

        init(log: ThreadLog) {
            self.log = log
        }

        deinit {
            log.names.withLock { $0.append(Thread.current.name) }
        }
    }

    /// Tests that compute on the GPU with MLX. They need no download.
    /// Set `ENABLE_MLX_TESTS=1` to run them, as `mise run test:mlx` does.
    @Suite(.enabled(if: shouldRunMLXTests), .serialized) struct InworldNetworkTests {
        /// The inverse transform recovers the signal, for lengths on and off the hop,
        /// and for a signal shorter than half a window.
        @Test(arguments: [384_000, 48_123, 700])
        func spectralTransformRoundTrips(length: Int) {
            let transform = InworldSpectralTransform(nFFT: 2_048, hop: 480)
            let signal = MLXRandom.normal([2, length]) * 0.1
            let restored = transform.inverse(transform.forward(signal), length: length)
            #expect(restored.shape == [2, length])
            #expect(abs(restored - signal).max().item(Float.self) < 1e-5)
        }

        /// With a hop larger than half the window, the windows end before the length that the caller asks for.
        /// The inverse keeps the samples that they cover and pads the rest with zeros, as `torch.istft` does.
        /// Here the windows cover 11 of 13 samples.
        @Test func inverseWithALongHopPadsTheSamplesThatNoWindowCovers() {
            let transform = InworldSpectralTransform(nFFT: 8, hop: 7)
            let signal = MLXRandom.normal([1, 13]) * 0.1
            let restored = transform.inverse(transform.forward(signal), length: 13)
            #expect(restored.shape == [1, 13])
            let values = restored.asArray(Float.self)
            let expected = signal.asArray(Float.self)
            #expect(zip(values.prefix(11), expected.prefix(11)).allSatisfy { abs($0 - $1) < 1e-5 })
            #expect(values.suffix(2) == [0, 0])
        }

        /// The Metal kernel gives the result of the same recurrence written in Swift.
        @Test func scanKernelMatchesTheRecurrence() {
            let (rows, frames, channels, states) = (3, 50, 8, 16)
            MLXRandom.seed(3)
            let u = MLXRandom.normal([rows, frames, channels])
            let delta = abs(MLXRandom.normal([rows, frames, channels])) * 0.5 + 0.01
            let a = -abs(MLXRandom.normal([channels, states])) - 0.1
            let b = MLXRandom.normal([rows, frames, states])
            let c = MLXRandom.normal([rows, frames, states])
            let d = MLXRandom.normal([channels])
            let z = MLXRandom.normal([rows, frames, channels])
            let y = InworldSelectiveScan.scan(u: u, delta: delta, a: a, b: b, c: c, d: d, z: z).asArray(Float.self)

            let (us, deltas, zs) = (u.asArray(Float.self), delta.asArray(Float.self), z.asArray(Float.self))
            let (rates, bs, cs, ds) = (
                a.asArray(Float.self), b.asArray(Float.self), c.asArray(Float.self), d.asArray(Float.self)
            )
            // A NaN does not raise the largest error below, so check for one first.
            #expect(y.count == rows * frames * channels)
            #expect(y.allSatisfy { $0.isFinite })
            var worst: Float = 0
            for row in 0 ..< rows {
                for channel in 0 ..< channels {
                    var h = [Float](repeating: 0, count: states)
                    for t in 0 ..< frames {
                        let at = (row * frames + t) * channels + channel
                        let bt = (row * frames + t) * states
                        var out: Float = 0
                        for n in 0 ..< states {
                            h[n] =
                                exp(deltas[at] * rates[channel * states + n]) * h[n] + deltas[at] * us[at] * bs[bt + n]
                            out += h[n] * cs[bt + n]
                        }
                        out += us[at] * ds[channel]
                        out *= zs[at] / (1 + exp(-zs[at]))
                        worst = max(worst, abs(out - y[at]) / max(1, abs(out)))
                    }
                }
            }
            #expect(worst < 1e-4)
        }

        /// A small checkpoint with random weights runs through the public API,
        /// and a stream gives the frames of Inworld's offline placement.
        @Test func smallCheckpointKeepsTheContractAndThePlacement() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint))
                #expect(model.availability == .available)
                #expect(try await model.assetInstallationRequest() == nil)
                let isolator = SoundIsolator(model: model)

                // 2.6 windows at 48 kHz, so the last window is off the hop.
                let samples = TestAudio.voice(seconds: 0.26)
                let runtime = try await InworldRuntime.shared(contentsOf: checkpoint)
                #expect(runtime.chunk == 4_800 && runtime.overlap == 1_200)

                // The offline render, with the length known, as upstream writes it.
                var expected = [Float](repeating: 0, count: samples.count)
                var weight = expected
                let starts = Array(stride(from: 0, to: samples.count - 4_800, by: 3_600)) + [samples.count - 4_800]
                for (index, start) in starts.enumerated() {
                    var w = [Float](repeating: 1, count: 4_800)
                    if index > 0 {
                        let fadeIn = starts[index - 1] + 3_600 - start
                        for i in 0 ..< fadeIn { w[i] = 0 }
                        let ramp = InworldWindowAssembler.linspace(0, 1, 1_200)
                        for i in 0 ..< 1_200 { w[fadeIn + i] = ramp[i] }
                    }
                    if start + 4_800 < samples.count {
                        let ramp = InworldWindowAssembler.linspace(1, 0, 1_200)
                        for i in 0 ..< 1_200 { w[3_600 + i] = ramp[i] }
                    }
                    let voice = try await runtime.render(Array(samples[start ..< start + 4_800]))
                    for i in 0 ..< 4_800 {
                        expected[start + i] += voice[i] * w[i]
                        weight[start + i] += w[i]
                    }
                }
                expected = zip(expected, weight).map { $0 / max($1, 1e-6) }
                #expect(expected.allSatisfy { $0.isFinite })

                let whole = try await isolator.isolate(try TestAudio.buffer([samples]))
                #expect(TestAudio.maximumDifference(TestAudio.channels(whole.buffer)[0], expected) < 1e-6)

                for size in [1_000, 4_800, 7_777] {
                    let buffers = try TestAudio.buffers([samples], size: size)
                    let stream = try await TestAudio.collect(isolator.streamIsolation(of: Buffers(buffers)))
                    #expect(stream.isolated[0].count == samples.count)
                    #expect(TestAudio.maximumDifference(stream.isolated[0], expected) < 1e-6)
                    #expect(stream.source[0] == samples)
                }
            }
        }

        /// Stereo input at another sample rate keeps its format and its length,
        /// and a clip shorter than one window is one pass.
        @Test(arguments: [0.26, 0.05])
        func otherFormatsKeepTheContract(seconds: Double) async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let isolator = SoundIsolator(model: InworldSoundIsolationModel(assets: .file(checkpoint)))
                let left = TestAudio.voice(seconds: seconds, sampleRate: 44_100, seed: 1)
                let right = TestAudio.voice(seconds: seconds, sampleRate: 44_100, seed: 2)
                let buffer = try TestAudio.buffer([left, right], sampleRate: 44_100)
                for policy in [IsolationOptions.ChannelPolicy.downmix, .perChannel] {
                    let audio = try await isolator.isolate(buffer, options: IsolationOptions(channelPolicy: policy))
                    let channels = TestAudio.channels(audio.buffer)
                    #expect(audio.buffer.format.sampleRate == 44_100)
                    #expect(channels.count == 2)
                    #expect(channels[0].count == left.count)
                    #expect(channels.allSatisfy { $0.allSatisfy(\.isFinite) })
                    // A downmix gives one result for both channels.
                    #expect((channels[0] == channels[1]) == (policy == .downmix))
                }
            }
        }

        /// Two calls that wait at the same time run one at a time,
        /// so the two together give the output of two calls in a row.
        /// Each call suspends during its render, so without the queue the second could start then.
        @Test func overlappingCallsRunOneAtATime() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint))
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                // Each piece is longer than a window, so each call renders.
                let piece = try AudioSamples(channels: [Array(TestAudio.voice(seconds: 0.26).prefix(7_000))])

                let inOrder = try await model.makeExecutor(for: request)
                var expected = try await inOrder.process(piece).channels[0]
                expected += try await inOrder.process(piece).channels[0]
                let expectedRest = try await inOrder.finish().channels[0]
                #expect(expected.count + expectedRest.count == 14_000)

                let executor = try #require(
                    try await model.makeExecutor(for: request) as? InworldSoundIsolationExecutor
                )
                // The test holds the queue until both calls wait, so the calls overlap.
                try await executor.admission.enter()
                var isHeld = true
                defer { if isHeld { executor.admission.leave() } }
                async let first = executor.process(piece)
                async let second = executor.process(piece)
                try await waitUntil("both calls wait") { executor.admission.waitingCount == 2 }
                executor.admission.leave()
                isHeld = false
                let (one, two) = try await (first.channels[0], second.channels[0])
                // The pieces are equal, so either call can be the first to run.
                #expect(one + two == expected || two + one == expected)
                #expect(try await executor.finish().channels[0] == expectedRest)
            }
        }

        /// A call that is cancelled while it waits for another leaves the queue and takes none of its input.
        @Test func callCancelledWhileItWaitsTakesNoInput() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint))
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                let piece = try AudioSamples(channels: [Array(TestAudio.voice(seconds: 0.26).prefix(7_000))])

                let alone = try await model.makeExecutor(for: request)
                let expected = try await alone.process(piece).channels[0]
                let expectedRest = try await alone.finish().channels[0]

                let executor = try #require(
                    try await model.makeExecutor(for: request) as? InworldSoundIsolationExecutor
                )
                // The test holds the queue, so the call waits. A failure below still releases it.
                try await executor.admission.enter()
                var isHeld = true
                defer { if isHeld { executor.admission.leave() } }
                let waiting = Task { try await executor.process(piece) }
                try await waitUntil("the call waits") { executor.admission.waitingCount == 1 }
                waiting.cancel()
                await #expect(throws: CancellationError.self) { _ = try await waiting.value }
                #expect(executor.admission.waitingCount == 0)
                executor.admission.leave()
                isHeld = false

                #expect(try await executor.process(piece).channels[0] == expected)
                #expect(try await executor.finish().channels[0] == expectedRest)
            }
        }

        /// Cancellation during the last GPU render of `process(_:)` or `finish()` throws `CancellationError`
        /// and leaves the executor's state unchanged.
        @Test(.timeLimit(.minutes(5))) func callCancelledDuringRenderThrowsAndPreservesState() async throws {
            // An element for each render that starts.
            let (starts, start) = AsyncStream<Void>.makeStream()
            let gate = DispatchSemaphore(value: 0)
            let blockNext = Mutex(true)
            let runtime = await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { samples in
                if blockNext.withLock({ $0 }) {
                    start.yield()
                    gate.wait()
                }
                return samples * 0.5
            }
            defer { gate.signal() }

            let executor = InworldSoundIsolationExecutor(runtime: runtime)
            let piece = try AudioSamples(channels: [[1, 2, 3, 4, 5, 6, 7, 8]])

            // Cancel during the only (last) window render in `process(_:)`.
            let processTask = Task { try await executor.process(piece) }
            for await _ in starts { break }
            processTask.cancel()
            gate.signal()
            await #expect(throws: CancellationError.self) { _ = try await processTask.value }

            // Because `process` rolled back, feeding the same input succeeds with the full output.
            blockNext.withLock { $0 = false }
            let processed = try await executor.process(piece).channels[0]
            #expect(processed == [0.5, 1, 1.5, 2, 2.5, 3])

            // Now add trailing samples and cancel during `finish()`'s render.
            _ = try await executor.process(try AudioSamples(channels: [[9, 10]]))
            blockNext.withLock { $0 = true }
            let finishTask = Task { try await executor.finish() }
            for await _ in starts { break }
            finishTask.cancel()
            gate.signal()
            await #expect(throws: CancellationError.self) { _ = try await finishTask.value }

            // `finish()` deferred its state mutation, so retrying succeeds and returns the remaining 4 frames.
            blockNext.withLock { $0 = false }
            let tail = try await executor.finish().channels[0]
            #expect(tail.count == 4)
        }

        /// An MLX error during a render throws `backendFailure` instead of stopping the process.
        /// The call leaves the executor as it was, so the same input works after the error.
        @Test func mlxErrorDuringRenderThrowsAndPreservesState() async throws {
            let fails = Mutex(true)
            let runtime = await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { samples in
                // No window has 1,000 samples, so MLX refuses the shape.
                fails.withLock { $0 } ? samples.reshaped([1, 1_000]) : samples * 0.5
            }
            let executor = InworldSoundIsolationExecutor(runtime: runtime)
            let isMLXFailure: (any Error) -> Bool = { error in
                guard let error = error as? SoundIsolationError, error.kind == .backendFailure else { return false }
                return error.underlyingError is MLXError
            }

            let piece = try AudioSamples(channels: [[1, 2, 3, 4, 5, 6, 7, 8]])
            await #expect {
                _ = try await executor.process(piece)
            } throws: {
                isMLXFailure($0)
            }
            fails.withLock { $0 = false }
            #expect(try await executor.process(piece).channels[0] == [0.5, 1, 1.5, 2, 2.5, 3])

            _ = try await executor.process(try AudioSamples(channels: [[9, 10]]))
            fails.withLock { $0 = true }
            await #expect {
                _ = try await executor.finish()
            } throws: {
                isMLXFailure($0)
            }
            fails.withLock { $0 = false }
            #expect(try await executor.finish().frameCount == 4)
        }

        /// A queued `process(_:)` or second `finish()` that runs after `finish()` is rejected with `invalidState`
        /// instead of slicing an empty window assembler buffer.
        @Test func callsAfterFinishAreRejectedWithoutTrapping() async throws {
            let runtime = await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
            let executor = InworldSoundIsolationExecutor(runtime: runtime)

            // Feed one full window (8 samples -> 6 emitted, 2 held).
            let firstWindow = try AudioSamples(channels: [[1, 2, 3, 4, 5, 6, 7, 8]])
            #expect(try await executor.process(firstWindow).frameCount == 6)

            // Hold admission, queue `finish()`, then queue `process(_:)` with one hop (6 samples).
            try await executor.admission.enter()
            var isHeld = true
            defer { if isHeld { executor.admission.leave() } }

            let finishTask = Task { try await executor.finish() }
            try await waitUntil("finish is queued") { executor.admission.waitingCount == 1 }
            let extraHop = try AudioSamples(channels: [[9, 10, 11, 12, 13, 14]])
            let processTask = Task { try await executor.process(extraHop) }
            try await waitUntil("process is queued behind finish") { executor.admission.waitingCount == 2 }

            executor.admission.leave()
            isHeld = false

            let tail = try await finishTask.value
            #expect(tail.frameCount == 2)

            await #expect {
                _ = try await processTask.value
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .invalidState
            }
            await #expect {
                _ = try await executor.finish()
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .invalidState
            }
        }

        /// Callers that ask for one checkpoint at the same time share one load,
        /// and they wait for it without a lock.
        @Test func callersForOneCheckpointShareOneLoad() async throws {
            let url = URL(fileURLWithPath: NSTemporaryDirectory()).appending(path: "\(UUID()).safetensors")
            let gate = SharedWorkTests.Gate()
            let loads = Mutex(0)
            let load: @Sendable (URL) async throws -> InworldRuntime = { _ in
                loads.withLock { $0 += 1 }
                await gate.wait()
                return await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
            }
            // A failure below still lets the load end.
            defer { gate.open() }
            let first = Task { try await InworldRuntime.shared(contentsOf: url, load: load) }
            let second = Task { try await InworldRuntime.shared(contentsOf: url, load: load) }
            try await waitUntil("both callers wait") { InworldRuntime.loadingCallerCount(contentsOf: url) == 2 }
            gate.open()
            let (one, two) = try await (first.value, second.value)
            #expect(one === two)
            // A caller after the load gets the runtime that is loaded.
            #expect(try await InworldRuntime.shared(contentsOf: url, load: load) === one)
            #expect(loads.withLock { $0 } == 1)
        }

        /// A file that replaces another at the same location gets a runtime of its own,
        /// while a stream still uses the runtime of the first file.
        @Test func replacedCheckpointFileGetsItsOwnRuntime() async throws {
            try await withTemporaryDirectory { directory in
                let url = directory.appending(path: "weights.safetensors")
                try Data([1]).write(to: url)
                let loads = Mutex(0)
                let load: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    loads.withLock { $0 += 1 }
                    return await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                let first = try await InworldRuntime.shared(contentsOf: url, load: load)
                #expect(try await InworldRuntime.shared(contentsOf: url, load: load) === first)
                #expect(loads.withLock { $0 } == 1)

                // Another file at the same location, as an atomic write makes it.
                try Data([1, 2]).write(to: url, options: .atomic)
                let second = try await InworldRuntime.shared(contentsOf: url, load: load)
                #expect(second !== first)
                #expect(loads.withLock { $0 } == 2)
                #expect(InworldRuntime.entryCount(at: url) == 2)
            }
        }

        /// The table does not keep an entry for each file that ever was at a location:
        /// a new file there removes the entries of earlier files that no stream uses.
        @Test func entriesOfEarlierFilesAtALocationAreRemoved() async throws {
            try await withTemporaryDirectory { directory in
                let url = directory.appending(path: "weights.safetensors")
                let load: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                var kept: InworldRuntime?
                for size in 1 ... 4 {
                    try Data(repeating: 1, count: size).write(to: url, options: .atomic)
                    // Each runtime before this one has no owner now.
                    kept = try await InworldRuntime.shared(contentsOf: url, load: load)
                }
                #expect(kept != nil)
                // The fourth file's entry, and the third's, whose runtime still had its owner during the fourth call.
                #expect(InworldRuntime.entryCount(at: url) == 2)
            }
        }

        /// Idle entries at other paths (including failed loads) are pruned so unique temporary URLs do not accumulate.
        @Test func idleEntriesAcrossDistinctURLsArePruned() async throws {
            try await withTemporaryDirectory { directory in
                let load: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                for index in 0 ..< 8 {
                    let url = directory.appending(path: "weights-\(index).safetensors")
                    try Data([UInt8(index)]).write(to: url)
                    let runtime = try await InworldRuntime.shared(contentsOf: url, load: load)
                    withExtendedLifetime(runtime) {}
                }
                // Wait for async actor deinit of previous runtimes on `InworldDevice`, then trigger a final lookup.
                let last = directory.appending(path: "weights-final.safetensors")
                try Data([99]).write(to: last)
                try await waitUntil("idle entries across paths are pruned") {
                    let runtime = try? await InworldRuntime.shared(contentsOf: last, load: load)
                    withExtendedLifetime(runtime) {}
                    return InworldRuntime.totalEntryCount <= 2
                }
                #expect(InworldRuntime.totalEntryCount <= 2)

                // A failed load at a unique URL also leaves no entry behind.
                struct LoadFailure: Error {}
                let failingURL = directory.appending(path: "failing.safetensors")
                try Data([1]).write(to: failingURL)
                await #expect(throws: LoadFailure.self) {
                    _ = try await InworldRuntime.shared(contentsOf: failingURL, load: { _ in throw LoadFailure() })
                }
                #expect(InworldRuntime.entryCount(at: failingURL) == 0)
            }
        }

        /// Pausing a caller between table lookup and `SharedWork` registration does not allow another path's
        /// pruning pass to evict the reserved entry and cause a duplicate load.
        @Test func reservedRuntimeEntryIsNotPrunedBeforeRegistration() async throws {
            try await withTemporaryDirectory { directory in
                let firstURL = directory.appending(path: "first.safetensors")
                let secondURL = directory.appending(path: "second.safetensors")
                try Data([1]).write(to: firstURL)
                try Data([2]).write(to: secondURL)

                let firstLoads = Mutex(0)
                let loadFirst: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    firstLoads.withLock { $0 += 1 }
                    return await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                let loadSecond: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }

                // While caller X is paused between reserving its entry and calling `work.value`,
                // caller Y looks up a different path and triggers pruning across all paths.
                let first = try await InworldRuntime.shared(
                    contentsOf: firstURL,
                    beforeWaiting: {
                        let other = try? await InworldRuntime.shared(contentsOf: secondURL, load: loadSecond)
                        withExtendedLifetime(other) {}
                    },
                    load: loadFirst
                )
                // Because X's entry stayed reserved, its loaded runtime was stored and reused by the next caller.
                let reused = try await InworldRuntime.shared(contentsOf: firstURL, load: loadFirst)
                #expect(reused === first)
                #expect(firstLoads.withLock { $0 } == 1)
            }
        }

        /// Keeping a completed or failed Inworld stream iterator alive does not pin the weights or MLX cache limit.
        @Test func finishedInworldIteratorRestoresCacheLimitWhileKeptAlive() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let isolator = SoundIsolator(model: InworldSoundIsolationModel(assets: .file(checkpoint)))

                // Set a custom limit above 512 MiB so we can observe both acquisition (512 MiB) and restoration.
                let previousLimit = Memory.cacheLimit
                let customLimit = 768 << 20
                let activeLimit = 512 << 20
                Memory.cacheLimit = customLimit
                defer { Memory.cacheLimit = previousLimit }

                // 1. Completed stream: observe 512 MiB mid-stream (small checkpoint chunk is 4,800 frames),
                // then confirm restoration to `customLimit` while keeping the finished iterator alive.
                let chunkBuffer = try TestAudio.buffer([Array(TestAudio.voice(seconds: 0.2).prefix(5_000))])
                var completed = isolator.streamIsolation(of: Buffers([chunkBuffer, chunkBuffer])).makeAsyncIterator()
                #expect(try await completed.next() != nil)
                #expect(Memory.cacheLimit == activeLimit)
                while try await completed.next() != nil {}
                try await waitUntil("MLX cache limit is restored after completion while iterator stays alive") {
                    Memory.cacheLimit == customLimit
                }
                #expect(Memory.cacheLimit == customLimit)
                withExtendedLifetime(completed) {}

                // 2. Failed stream: observe 512 MiB mid-stream, throw from the source, and confirm restoration
                // while keeping the failed iterator alive.
                struct SourceBoom: Error {}
                let sentFirst = Mutex(false)
                let failingSource = Buffers {
                    let alreadySent = sentFirst.withLock { flag in
                        let was = flag
                        flag = true
                        return was
                    }
                    if alreadySent { throw SourceBoom() }
                    return chunkBuffer
                }
                var failed = isolator.streamIsolation(of: failingSource).makeAsyncIterator()
                #expect(try await failed.next() != nil)
                #expect(Memory.cacheLimit == activeLimit)
                await #expect(throws: SourceBoom.self) {
                    _ = try await failed.next()
                }
                try await waitUntil("MLX cache limit is restored after failure while iterator stays alive") {
                    Memory.cacheLimit == customLimit
                }
                #expect(Memory.cacheLimit == customLimit)
                withExtendedLifetime(failed) {}
            }
        }

        /// MLX opens the location again after the key is made.
        /// A file that changes in between is refused, and its weights do not go under the key of the earlier file.
        @Test func fileThatChangesDuringTheLoadIsRefused() async throws {
            try await withTemporaryDirectory { directory in
                let url = directory.appending(path: "weights.safetensors")
                try Data([1]).write(to: url)
                let load: @Sendable (URL) async throws -> InworldRuntime = { url in
                    try Data([1, 2]).write(to: url, options: .atomic)
                    return await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                await #expect {
                    _ = try await InworldRuntime.shared(contentsOf: url, load: load)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
            }
        }

        /// A file replaced between verification and runtime key creation is refused,
        /// even if another caller already loaded the replacement through `.file`.
        @Test func fileReplacedBeforeKeyCreationIsRefused() async throws {
            try await withTemporaryDirectory { directory in
                let url = directory.appending(path: "weights.safetensors")
                try Data([1]).write(to: url)
                let verifiedIdentity = try #require(InworldAssetStore.fileIdentity(url))

                // Replace the file before the runtime creates its key, and load the replacement unverified.
                try Data([1, 2]).write(to: url, options: .atomic)
                let loads = Mutex(0)
                let load: @Sendable (URL) async throws -> InworldRuntime = { _ in
                    loads.withLock { $0 += 1 }
                    return await InworldRuntime(sampleRate: 48_000, chunk: 8, overlap: 2) { $0 }
                }
                let unverified = try await InworldRuntime.shared(contentsOf: url, load: load)
                #expect(loads.withLock { $0 } == 1)

                // A built-in caller carrying the verified identity refuses both loading and reusing the replacement.
                await #expect {
                    _ = try await InworldRuntime.shared(
                        contentsOf: url,
                        expectedIdentity: verifiedIdentity,
                        load: load
                    )
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(loads.withLock { $0 } == 1)
                withExtendedLifetime(unverified) {}

                // Exercise `InworldSoundIsolationModel.makeExecutor(for:)` directly with a built-in store,
                // swapping the snapshot file between marker verification and runtime loading.
                let verifiedFile = directory.appending(path: "verified.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: verifiedFile)
                let verifiedBytes = try Data(contentsOf: verifiedFile)
                let otherFile = directory.appending(path: "other.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: otherFile)
                let otherBytes = try Data(contentsOf: otherFile)

                let server = StubModelServer(files: [InworldFixture.path: verifiedBytes])
                let store = server.makeStore(root: directory.appending(path: "cache-root"))
                let checkpoint = InworldFixture.checkpoint(for: verifiedBytes)
                try await store.install(checkpoint)
                let snapshot = store.fileURL(for: checkpoint)

                let builtInModel = InworldSoundIsolationModel(assets: .builtIn, checkpoint: checkpoint, store: store)
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                await #expect {
                    _ = try await builtInModel.makeExecutor(for: request) {
                        // Replace the verified snapshot with another file after the factory checked the marker.
                        try? otherBytes.write(to: snapshot, options: .atomic)
                    }
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
            }
        }

        /// Reading through an open checked file descriptor catches an A -> B -> A swap during open
        /// as well as in-place edits during read, and supports checkpoints with non-`.safetensors` filenames.
        @Test func verifiedByteLoadCatchesSwapAndSupportsArbitraryFilename() async throws {
            try await withTemporaryDirectory { directory in
                // 1. A valid checkpoint named `voice.bin` loads and isolates cleanly via `.file`.
                let written = directory.appending(path: "small.safetensors")
                let binCheckpoint = directory.appending(path: "voice.bin")
                try InworldFixture.writeSmallCheckpoint(to: written)
                try FileManager.default.moveItem(at: written, to: binCheckpoint)
                let binModel = InworldSoundIsolationModel(assets: .file(binCheckpoint))
                #expect(binModel.availability == .available)
                let audio = try await SoundIsolator(model: binModel)
                    .isolate(try TestAudio.buffer([TestAudio.voice(seconds: 0.05)]))
                #expect(audio.buffer.frameLength == 2_400)

                // 2. A file replaced with B for the open and restored to A afterward is rejected by `fstat`,
                // even though the path points back to A when reading finishes.
                let fileA = directory.appending(path: "a.safetensors")
                let fileB = directory.appending(path: "b.safetensors")
                let link = directory.appending(path: "active.safetensors")
                try Data(repeating: 1, count: 64).write(to: fileA)
                try Data(repeating: 2, count: 64).write(to: fileB)
                try FileManager.default.createSymbolicLink(at: link, withDestinationURL: fileA)
                let identityA = try #require(InworldAssetStore.fileIdentity(link))

                // Redirect link to B before open, then restore link to A inside `afterOpen`!
                try FileManager.default.removeItem(at: link)
                try FileManager.default.createSymbolicLink(at: link, withDestinationURL: fileB)
                #expect {
                    _ = try InworldRuntime.readVerifiedData(from: link, matching: identityA) {
                        try? FileManager.default.removeItem(at: link)
                        try? FileManager.default.createSymbolicLink(at: link, withDestinationURL: fileA)
                    }
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(InworldAssetStore.fileIdentity(link) == identityA)

                // 3. A same-size in-place edit after reading is caught by the second descriptor check.
                let editable = directory.appending(path: "editable.safetensors")
                try Data(repeating: 7, count: 64).write(to: editable)
                let editableIdentity = try #require(InworldAssetStore.fileIdentity(editable))
                #expect {
                    _ = try InworldRuntime.readVerifiedData(from: editable, matching: editableIdentity) {
                        // Do nothing after open so the first fstat succeeds.
                    } afterRead: {
                        // Modify one byte in place after reading finishes, keeping size and inode identical.
                        if let handle = try? FileHandle(forUpdating: editable) {
                            try? handle.seek(toOffset: 0)
                            try? handle.write(contentsOf: Data([9]))
                            try? handle.close()
                        }
                    }
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }

                // 4. A truncated safetensors payload is rejected before MLX reads any tensor bytes.
                let truncated = directory.appending(path: "truncated.safetensors")
                let fullBytes = try Data(contentsOf: binCheckpoint)
                // Keep the valid JSON header and cut the tensor payload in half.
                let headerLength = fullBytes.prefix(8).withUnsafeBytes {
                    Int(UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)))
                }
                let halfPayload = 8 + headerLength + (fullBytes.count - 8 - headerLength) / 2
                try fullBytes.prefix(halfPayload).write(to: truncated)
                let truncatedModel = InworldSoundIsolationModel(assets: .file(truncated))
                await #expect {
                    _ = try await truncatedModel.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                    )
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
                }

                // 5. An evaluation error during tensor materialization injected through `makeExecutor(for:)`
                // is wrapped in `.backendFailure` with the original underlying error preserved.
                struct EvaluationFailure: Error {}
                let evalFailCheckpoint = directory.appending(path: "eval-fail.safetensors")
                try fullBytes.write(to: evalFailCheckpoint)
                let evalFailModel = InworldSoundIsolationModel(assets: .file(evalFailCheckpoint))
                await #expect {
                    _ = try await evalFailModel.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1),
                        evaluate: { _ in throw EvaluationFailure() }
                    )
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .backendFailure else {
                        return false
                    }
                    return error.underlyingError is EvaluationFailure
                }
            }
        }

        /// Checkpoint reading enforces the documented size limit before allocation and stops at the expected length
        /// with a growth error when a file grows after the first descriptor check.
        /// (Writerless FIFO rejection is verified in an isolated child process in `InworldAssetTests`.)
        @Test func checkpointReadBoundsSparseAndGrowingFiles() async throws {
            try await withTemporaryDirectory { directory in
                // 1. A huge sparse file exceeding `maximumCheckpointByteCount` fails before allocation.
                let sparse = directory.appending(path: "sparse.safetensors")
                let fd = open(sparse.path, O_CREAT | O_RDWR | O_TRUNC, 0o600)
                try #require(fd >= 0)
                let oversized = InworldRuntime.maximumCheckpointByteCount + 4_096
                #expect(ftruncate(fd, off_t(oversized)) == 0)
                close(fd)
                let sparseModel = InworldSoundIsolationModel(assets: .file(sparse))
                await #expect {
                    _ = try await sparseModel.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                    )
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
                }

                // 2. Appending after the first descriptor check passes triggers the bounded-read EOF growth error.
                let growing = directory.appending(path: "growing.safetensors")
                try Data(repeating: 3, count: 64).write(to: growing)
                let growingIdentity = try #require(InworldAssetStore.fileIdentity(growing))
                #expect {
                    _ = try InworldRuntime.readVerifiedData(
                        from: growing,
                        matching: growingIdentity,
                        afterFirstCheck: {
                            if let handle = try? FileHandle(forUpdating: growing) {
                                _ = try? handle.seekToEnd()
                                try? handle.write(contentsOf: Data(repeating: 4, count: 32))
                                try? handle.close()
                            }
                        }
                    )
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains("grew while it was read")
                }
            }
        }

        /// `validateSafetensors` rejects overlapping nonempty tensor ranges and headers of 100,000,000 bytes or more
        /// before JSON parsing or MLX evaluation, while allowing disjoint and empty tensor ranges.
        @Test func safetensorsRejectsOverlappingTensorRangesAndOversizedHeader() async throws {
            func makeSafetensors(headerJSON: String, payloadByteCount: Int) -> Data {
                let headerBytes = Data(headerJSON.utf8)
                var length = UInt64(headerBytes.count).littleEndian
                var result = Data(bytes: &length, count: 8)
                result.append(headerBytes)
                result.append(Data(repeating: 0, count: payloadByteCount))
                return result
            }

            // 1. Two tensor names sharing the exact same 8-byte range are rejected as `.unsupportedCheckpoint`.
            let sharedRange = makeSafetensors(
                headerJSON: """
                    {"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
                    """,
                payloadByteCount: 8
            )
            #expect {
                try InworldRuntime.validateSafetensors(data: sharedRange, name: "overlap.safetensors")
            } throws: { error in
                guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                    return false
                }
                return error.message.contains("overlaps")
            }

            // Also verify the rejection flows through `InworldSoundIsolationModel.makeExecutor(for:)`.
            try await withTemporaryDirectory { directory in
                let overlapFile = directory.appending(path: "overlap.safetensors")
                try sharedRange.write(to: overlapFile)
                let model = InworldSoundIsolationModel(assets: .file(overlapFile))
                await #expect {
                    _ = try await model.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                    )
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains("overlaps")
                }
            }

            // 2. Partially overlapping nonempty ranges are rejected; adjacent and empty ranges are accepted.
            let partialOverlap = makeSafetensors(
                headerJSON: """
                    {"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}
                    """,
                payloadByteCount: 12
            )
            #expect {
                try InworldRuntime.validateSafetensors(data: partialOverlap, name: "partial.safetensors")
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
            }

            let disjointAndEmpty = makeSafetensors(
                headerJSON: """
                    {"empty":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
                    """,
                payloadByteCount: 16
            )
            try InworldRuntime.validateSafetensors(data: disjointAndEmpty, name: "valid.safetensors")

            // 2b. Headers with zero nonempty tensor ranges (all-empty tensors or `{}`) must not trap.
            let allEmptyTensors = makeSafetensors(
                headerJSON: """
                    {"empty1":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"empty2":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}
                    """,
                payloadByteCount: 0
            )
            try InworldRuntime.validateSafetensors(data: allEmptyTensors, name: "all-empty.safetensors")

            try await withTemporaryDirectory { directory in
                let emptyObject = makeSafetensors(headerJSON: "{}", payloadByteCount: 0)
                let emptyFile = directory.appending(path: "empty-header.safetensors")
                try emptyObject.write(to: emptyFile)
                let emptyModel = InworldSoundIsolationModel(assets: .file(emptyFile))
                await #expect {
                    _ = try await emptyModel.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                    )
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
                }
            }

            // 3. A header of 100,000,000 bytes or more is rejected before copying or parsing JSON.
            var hugeLength = InworldRuntime.maximumSafetensorsHeaderByteCount.littleEndian
            var hugeHeader = Data(bytes: &hugeLength, count: 8)
            hugeHeader.append(Data(repeating: 0, count: 16))
            #expect {
                try InworldRuntime.validateSafetensors(data: hugeHeader, name: "huge-header.safetensors")
            } throws: { error in
                guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                    return false
                }
                return error.message.contains("exceeds the maximum")
            }

            // Also verify the header limit triggers before JSON parsing when `headerLength <= data.count - 8`.
            #expect {
                try InworldRuntime.validateSafetensors(
                    data: disjointAndEmpty,
                    name: "limited-header.safetensors",
                    maximumHeaderByteCount: 16
                )
            } throws: { error in
                guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                    return false
                }
                return error.message.contains("exceeds the maximum")
            }
        }

        /// The last owner of a runtime can be on any thread.
        /// The runtime, with its compiled function, is released on the thread of `InworldDevice`.
        @Test func runtimeIsReleasedOnTheDeviceThread() async throws {
            let log = ThreadLog()
            do {
                // The closure is the mark's only owner, so the mark is released with the runtime.
                let runtime = await InworldRuntime(sampleRate: 48_000, chunk: 4, overlap: 1) {
                    [mark = ReleaseMark(log: log)] samples in
                    withExtendedLifetime(mark) { samples }
                }
                #expect(runtime.chunk == 4)
            }
            try await waitUntil("the runtime is released") { log.names.withLock { !$0.isEmpty } }
            #expect(log.names.withLock { $0 } == [InworldDevice.threadName])
        }

        /// The runtime renders on the thread of `InworldDevice`,
        /// not on the caller's thread or a thread of the cooperative pool.
        @Test func renderRunsOnTheDeviceThread() async throws {
            let threads = Mutex<[String?]>([])
            let runtime = await InworldRuntime(sampleRate: 48_000, chunk: 4, overlap: 1) { samples in
                threads.withLock { $0.append(Thread.current.name) }
                return samples * 2
            }
            #expect(try await runtime.render([1, 2, 3, 4]) == [2, 4, 6, 8])
            #expect(try await Task.detached { try await runtime.render([1, 2, 3, 4]) }.value == [2, 4, 6, 8])
            #expect(threads.withLock { $0 } == [InworldDevice.threadName, InworldDevice.threadName])
        }

        @Test func audioThatIsNotFiniteIsRefused() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint))
                let isolator = SoundIsolator(model: model)
                let executor = try await model.makeExecutor(
                    for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                )
                for badValue in [Float.nan, .infinity, -.infinity] {
                    var samples = TestAudio.voice(seconds: 0.1)
                    samples[100] = badValue
                    let buffer = try TestAudio.buffer([samples])
                    await #expect {
                        _ = try await isolator.isolate(buffer)
                    } throws: { error in
                        (error as? SoundIsolationError)?.kind == .invalidAudio
                    }
                    // Also send nonfinite samples directly to the Inworld executor, bypassing `Intake`.
                    await #expect {
                        _ = try await executor.process(try AudioSamples(channels: [samples]))
                    } throws: { error in
                        (error as? SoundIsolationError)?.kind == .invalidAudio
                    }
                }
            }
        }

        /// A weight whose shape does not follow from the configuration is an error with the weight's name,
        /// before the network computes with it.
        @Test(arguments: [
            ("blocks.1.time_mamba.forward_blocks.A_log", [32, 5]),
            ("blocks.1.freq_mamba.backward_blocks.conv1d.weight", [32, 1, 3]),
            ("blocks.0.time_transformer.attn.qkv.weight", [48, 12]),
            ("band_embedding", [3, 16]),
            ("encoders.0.1.bias", [15]),
        ])
        func checkpointWithAWrongShapeIsRefused(name: String, shape: [Int]) async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint) { arrays in
                    #expect(arrays[name] != nil && arrays[name]?.shape != shape)
                    arrays[name] = MLXArray.zeros(shape)
                }
                let isolator = SoundIsolator(model: InworldSoundIsolationModel(assets: .file(checkpoint)))
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.1)])
                await #expect {
                    _ = try await isolator.isolate(buffer)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains(name)
                }
            }
        }

        /// A weight of the right shape that is not a real floating-point array is an error with the weight's name,
        /// before the network computes with it.
        @Test(arguments: [
            ("policy_embedding.weight", DType.complex64),
            ("blocks.0.time_transformer.attn.qkv.weight", .complex64),
            ("band_embedding", .int32),
        ])
        func checkpointWithAWrongTypeIsRefused(name: String, type: DType) async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                let json = try InworldFixture.configuration(
                    InworldFixture.smallConfiguration,
                    setting: InworldFixture.voiceFields
                )
                try InworldFixture.writeSmallCheckpoint(to: checkpoint, configuration: json) { arrays in
                    let weight = arrays[name]
                    #expect(weight != nil)
                    arrays[name] = weight?.asType(type)
                }
                let isolator = SoundIsolator(model: InworldSoundIsolationModel(assets: .file(checkpoint)))
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.1)])
                await #expect {
                    _ = try await isolator.isolate(buffer)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains(name)
                }
            }
        }

        /// A row of the policy embedding changes the voice, and a row of zeros gives the network without policies.
        /// The policies share one loaded checkpoint, whose weights for vocals are not evaluated.
        @Test func policiesSelectTheirRowsOfOneCheckpoint() async throws {
            try await withTemporaryDirectory { directory in
                let json = try InworldFixture.configuration(
                    InworldFixture.smallConfiguration,
                    setting: InworldFixture.voiceFields
                )
                let unusedShape = [3, 5, 7]
                let checkpoint = directory.appending(path: "policies.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint, configuration: json) { arrays in
                    let rows = arrays["policy_embedding.weight"]
                    #expect(rows?.shape == [2, 16])
                    if let rows { arrays["policy_embedding.weight"] = stacked([rows[0] * 0, rows[1]]) }
                    arrays["vocals_decoder.unused"] = MLXArray.ones(unusedShape)
                }
                let plain = directory.appending(path: "plain.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: plain)

                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.26)])
                func voice(_ model: InworldSoundIsolationModel) async throws -> [Float] {
                    TestAudio.channels(try await SoundIsolator(model: model).isolate(buffer).buffer)[0]
                }
                let reference = try await voice(InworldSoundIsolationModel(assets: .file(plain)))
                let standard = try await voice(InworldSoundIsolationModel(assets: .file(checkpoint)))
                let foreground = try await voice(
                    InworldSoundIsolationModel(assets: .file(checkpoint), policy: .foreground)
                )
                let both = try await voice(InworldSoundIsolationModel(assets: .file(checkpoint), policy: .both))
                #expect(standard == foreground)
                #expect(TestAudio.maximumDifference(foreground, reference) < 1e-6)
                #expect(TestAudio.maximumDifference(both, reference) > 1e-3)

                let shapes = Mutex<[[Int]]>([])
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                let first = try await InworldSoundIsolationModel(assets: .file(checkpoint), policy: .foreground)
                    .makeExecutor(
                        for: request,
                        evaluate: { arrays in
                            shapes.withLock { $0 += arrays.map(\.shape) }
                            try checkedEval(arrays)
                        }
                    )
                let evaluated = shapes.withLock { $0 }
                #expect(evaluated.contains([2, 16]))
                #expect(!evaluated.contains(unusedShape))
                // Another policy uses the checkpoint that is loaded.
                let second = try await InworldSoundIsolationModel(assets: .file(checkpoint), policy: .both)
                    .makeExecutor(for: request, evaluate: { _ in Issue.record("The checkpoint was loaded again.") })
                #expect(InworldRuntime.entryCount(at: checkpoint) == 1)
                withExtendedLifetime((first, second)) {}
            }
        }

        /// A checkpoint without a choice of voices refuses each policy, also the one that describes it best.
        @Test(arguments: [InworldSoundIsolationModel.Policy.foreground, .both])
        func policyThatTheCheckpointDoesNotHaveIsRefused(policy: InworldSoundIsolationModel.Policy) async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: checkpoint)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint), policy: policy)
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.1)])
                await #expect {
                    _ = try await SoundIsolator(model: model).isolate(buffer)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedConfiguration else {
                        return false
                    }
                    return error.message.contains(policy.description)
                }
            }
        }

        /// A checkpoint with a field that the package does not implement is an error before any audio runs,
        /// although the file has every weight that the network reads.
        @Test func checkpointWithAnUnknownFieldIsRefused() async throws {
            try await withTemporaryDirectory { directory in
                let checkpoint = directory.appending(path: "small.safetensors")
                let json = try InworldFixture.configuration(
                    InworldFixture.smallConfiguration,
                    setting: #""future_knob": true"#
                )
                try InworldFixture.writeSmallCheckpoint(to: checkpoint, configuration: json)
                let model = InworldSoundIsolationModel(assets: .file(checkpoint))
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                await #expect {
                    _ = try await model.makeExecutor(for: request)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains("future_knob")
                }
            }
        }

        @Test func fileThatIsNotACheckpointIsRefused() async throws {
            try await withTemporaryDirectory { directory in
                let file = directory.appending(path: "other.safetensors")
                try save(arrays: ["weight": MLXArray.ones([2])], url: file)
                let isolator = SoundIsolator(model: InworldSoundIsolationModel(assets: .file(file)))
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.1)])
                await #expect {
                    _ = try await isolator.isolate(buffer)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
                }
            }
        }

        /// A missing tensor and an unreadable checkpoint file produce consistent `SoundIsolationError` kinds
        /// through both `SoundIsolator` and `InworldSoundIsolationModel.makeExecutor(for:)`.
        @Test func missingWeightAndUnreadableFileThrowConsistentErrors() async throws {
            try await withTemporaryDirectory { directory in
                let missingWeight = directory.appending(path: "missing-weight.safetensors")
                try InworldFixture.writeSmallCheckpoint(to: missingWeight) { arrays in
                    #expect(arrays.removeValue(forKey: "band_embedding") != nil)
                }
                let missingModel = InworldSoundIsolationModel(assets: .file(missingWeight))
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.1)])

                await #expect {
                    _ = try await missingModel.makeExecutor(for: request)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains("band_embedding")
                }
                await #expect {
                    _ = try await SoundIsolator(model: missingModel).isolate(buffer)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .unsupportedCheckpoint else {
                        return false
                    }
                    return error.message.contains("band_embedding")
                }

                // An unreadable file (permission denied) is wrapped in `backendFailure` at both entry points.
                let unreadable = directory.appending(path: "unreadable.safetensors")
                try Data(repeating: 1, count: 64).write(to: unreadable)
                #expect(chmod(unreadable.path, 0) == 0)
                defer { _ = chmod(unreadable.path, 0o600) }
                let unreadableModel = InworldSoundIsolationModel(assets: .file(unreadable))

                await #expect {
                    _ = try await unreadableModel.makeExecutor(for: request)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .backendFailure
                }
                await #expect {
                    _ = try await SoundIsolator(model: unreadableModel).isolate(buffer)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .backendFailure
                }
            }
        }
    }
#endif
