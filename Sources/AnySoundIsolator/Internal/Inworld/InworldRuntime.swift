#if MLX
    import Darwin
    import Foundation
    import MLX
    import Synchronization

    /// The global actor of the package's MLX work: loading checkpoints and rendering windows.
    ///
    /// A call waits for the GPU, about 0.6 seconds for one window on an M4 Max,
    /// so the work runs on a thread of its own and not on Swift's cooperative pool,
    /// and callers suspend while it runs.
    /// The thread is the same for the life of the process.
    /// MLX keeps a compiled function's trace for each thread that calls it,
    /// and each new thread traces the function again,
    /// so a dispatch queue, whose worker threads come and go, would add traces without a limit.
    /// One actor for every runtime also matches MLX:
    /// the GPU is one device, and MLX schedules every evaluation under one process-wide lock.
    @globalActor actor InworldDevice {
        static let shared = InworldDevice()

        /// The name of the thread that runs the work.
        static let threadName = "AnySoundIsolator.Inworld"

        private let executor = ThreadExecutor(name: threadName)

        nonisolated var unownedExecutor: UnownedSerialExecutor { executor.asUnownedSerialExecutor() }
    }

    /// A serial executor that runs its jobs, in order, on one thread that it starts.
    ///
    /// The thread waits on a condition while there are no jobs and never ends,
    /// so the executor must live as long as the process.
    final class ThreadExecutor: SerialExecutor, @unchecked Sendable {
        // The condition guards `jobs`. The thread is set once in the initializer.
        private let condition = NSCondition()
        private var jobs: [UnownedJob] = []
        private var thread: Thread?

        init(name: String) {
            let thread = Thread { [unowned self] in run() }
            thread.name = name
            thread.qualityOfService = .userInitiated
            self.thread = thread
            thread.start()
        }

        func enqueue(_ job: consuming ExecutorJob) {
            let job = UnownedJob(job)
            condition.withLock {
                jobs.append(job)
                condition.signal()
            }
        }

        func checkIsolated() {
            precondition(Thread.current === thread, "The code is not on the executor's thread.")
        }

        private func run() -> Never {
            while true {
                let job = condition.withLock {
                    while jobs.isEmpty { condition.wait() }
                    return jobs.removeFirst()
                }
                job.runSynchronously(on: asUnownedSerialExecutor())
            }
        }
    }

    /// A loaded Inworld checkpoint, which renders one window at a time on the GPU.
    ///
    /// The runtime is isolated to ``InworldDevice``,
    /// so loading and rendering run on its thread, and the streams that share a runtime render in turn.
    @InworldDevice final class InworldRuntime {
        /// Evaluates a batch of lazy tensor arrays; tests replace this to inject evaluation errors.
        typealias TensorEvaluator = @Sendable ([MLXArray]) throws -> Void

        /// Maximum checkpoint file size the runtime reads into memory (1 GiB).
        ///
        /// The released offline checkpoint is 256 MB; this bound prevents unbounded allocation
        /// when a caller supplies a huge or sparse file through ``InworldSoundIsolationModel/Assets/file(_:)``.
        nonisolated static let maximumCheckpointByteCount: Int64 = 1 << 30

        /// Maximum safetensors JSON header length accepted before copying or parsing (matching MLX's limit).
        nonisolated static let maximumSafetensorsHeaderByteCount: UInt64 = 100_000_000

        /// Runs blocking checkpoint reads off Swift's cooperative thread pool.
        private nonisolated static let files = BlockingFileWork(label: "AnySoundIsolator.InworldRuntime.files")

        /// The sample rate of the audio that the network reads and writes, in hertz.
        nonisolated let sampleRate: Int
        /// The number of samples in a window.
        nonisolated let chunk: Int
        /// The number of samples in the crossfade between two windows.
        nonisolated let overlap: Int

        /// The network, compiled by MLX.
        /// MLX fuses chains of elementwise operations into Metal kernels that it builds at run time,
        /// which made a window about 30 percent faster in the port's measurements.
        /// For a checkpoint with policies, the function applies the first one.
        private let forward: (MLXArray) -> MLXArray
        /// The network with each policy that the checkpoint has. The functions share the weights.
        private let policyForwards: [InworldSoundIsolationModel.Policy: (MLXArray) -> MLXArray]
        /// The policies that the checkpoint has, or none when its one policy is fixed in its weights.
        nonisolated let policies: Set<InworldSoundIsolationModel.Policy>

        /// Creates a runtime from functions that render one window.
        init(
            sampleRate: Int,
            chunk: Int,
            overlap: Int,
            policyForwards: [InworldSoundIsolationModel.Policy: (MLXArray) -> MLXArray] = [:],
            forward: @escaping (MLXArray) -> MLXArray
        ) {
            self.sampleRate = sampleRate
            self.chunk = chunk
            self.overlap = overlap
            self.forward = forward
            self.policyForwards = policyForwards
            policies = Set(policyForwards.keys)
            BufferCacheLimit.acquire()
        }

        /// Loads a checkpoint from verified safetensors bytes.
        ///
        /// Validates every tensor's byte range against `data` before handing the bytes to MLX
        /// and evaluates tensors one at a time so older MLX memory readers cannot silently read
        /// past the end of `data` or race on a shared reader offset.
        /// Tensors that the network does not use, such as those for sung vocals, are never evaluated,
        /// so they take no memory after the load.
        ///
        /// - Parameters:
        ///   - data: The safetensors payload already read from a verified file handle.
        ///   - name: The file name for error messages.
        ///   - evaluate: Evaluates each tensor array; tests replace this to inject evaluation errors.
        /// - Throws: A ``SoundIsolationError`` when the bytes are not a checkpoint that the package runs,
        ///   or an MLX error when the payload cannot be parsed or evaluated.
        convenience init(
            data: Data,
            name: String,
            evaluate: ([MLXArray]) throws -> Void = { try checkedEval($0) }
        ) throws {
            try Self.validateSafetensors(data: data, name: name)
            let (arrays, metadata) = try loadArraysAndMetadata(data: data)
            guard let json = metadata["config"] else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not an Inworld checkpoint: its metadata has no configuration."
                )
            }
            let configuration: InworldConfiguration
            do {
                configuration = try InworldConfiguration(json: Data(json.utf8))
            } catch let error as SoundIsolationError {
                throw error
            } catch {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "The configuration in \(name) cannot be read: \(error.localizedDescription)"
                )
            }
            let network = try Device.withDefaultDevice(.gpu) {
                let network = try InworldNetwork(configuration: configuration, weights: arrays)
                for key in network.weightNames.sorted() {
                    if let tensor = arrays[key] {
                        try evaluate([tensor])
                    }
                }
                return network
            }
            let (chunk, overlap) = configuration.windowSamples
            func compiled(_ policyRow: MLXArray?) -> (MLXArray) -> MLXArray {
                compile(inputs: [], outputs: []) { network($0, policyRow: policyRow) }
            }
            var policyForwards: [InworldSoundIsolationModel.Policy: (MLXArray) -> MLXArray] = [:]
            if let rows = network.policyEmbedding {
                for (index, policy) in InworldSoundIsolationModel.Policy.speech.enumerated() {
                    policyForwards[policy] = compiled(rows[index])
                }
            }
            self.init(
                sampleRate: configuration.sampleRate,
                chunk: chunk,
                overlap: overlap,
                policyForwards: policyForwards,
                forward: InworldSoundIsolationModel.Policy.speech.first.flatMap { policyForwards[$0] } ?? compiled(nil)
            )
        }

        /// Validates a safetensors payload's header and every tensor's byte range against `data`,
        /// rejecting oversized headers and overlapping nonempty tensor ranges before MLX evaluation.
        nonisolated static func validateSafetensors(
            data: Data,
            name: String,
            maximumHeaderByteCount: UInt64 = maximumSafetensorsHeaderByteCount
        ) throws {
            guard data.count >= 8 else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not a valid safetensors file: the file is shorter than the 8-byte header length."
                )
            }
            var rawHeaderLength: UInt64 = 0
            withUnsafeMutableBytes(of: &rawHeaderLength) { destination in
                _ = data.copyBytes(to: destination, from: 0 ..< 8)
            }
            let headerLength = UInt64(littleEndian: rawHeaderLength)
            guard headerLength < maximumHeaderByteCount else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not a valid safetensors file: its header length (\(headerLength)) exceeds the maximum (\(maximumHeaderByteCount - 1) bytes)."
                )
            }
            guard headerLength > 0, headerLength <= UInt64(data.count - 8) else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not a valid safetensors file: its header length (\(headerLength)) exceeds the file size."
                )
            }
            let headerEnd = 8 + Int(headerLength)
            let headerObject: Any
            do {
                headerObject = try JSONSerialization.jsonObject(with: data.subdata(in: 8 ..< headerEnd))
            } catch {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not a valid safetensors file: its header is not valid JSON."
                )
            }
            guard let header = headerObject as? [String: Any] else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(name) is not a valid safetensors file: its header is not a JSON object."
                )
            }
            let payloadLength = Int64(data.count - headerEnd)
            let dtypeByteWidths: [String: Int64] = [
                "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
                "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
                "I32": 4, "U32": 4, "F32": 4,
                "I64": 8, "U64": 8, "F64": 8, "C64": 8,
                "C128": 16,
            ]
            var nonemptyRanges: [(start: Int64, end: Int64, name: String)] = []
            for (tensorName, rawEntry) in header where tensorName != "__metadata__" {
                guard let entry = rawEntry as? [String: Any],
                    let dtype = entry["dtype"] as? String,
                    let shapeNumbers = entry["shape"] as? [NSNumber],
                    let offsetNumbers = entry["data_offsets"] as? [NSNumber],
                    offsetNumbers.count == 2
                else {
                    throw SoundIsolationError.unsupportedCheckpoint(
                        "\(name) is not a valid safetensors file: tensor \(tensorName) has a malformed header entry."
                    )
                }
                guard let start = nonNegativeInt64(offsetNumbers[0]),
                    let end = nonNegativeInt64(offsetNumbers[1]),
                    start <= end, end <= payloadLength
                else {
                    throw SoundIsolationError.unsupportedCheckpoint(
                        "\(name) is not a valid safetensors file: tensor \(tensorName) byte range exceeds the payload."
                    )
                }
                var elementCount: Int64 = 1
                for dimensionNumber in shapeNumbers {
                    guard let dimension = nonNegativeInt64(dimensionNumber) else {
                        throw SoundIsolationError.unsupportedCheckpoint(
                            "\(name) is not a valid safetensors file: tensor \(tensorName) has an invalid shape."
                        )
                    }
                    let (product, overflow) = elementCount.multipliedReportingOverflow(by: dimension)
                    guard !overflow else {
                        throw SoundIsolationError.unsupportedCheckpoint(
                            "\(name) is not a valid safetensors file: tensor \(tensorName) shape overflows."
                        )
                    }
                    elementCount = product
                }
                if let byteWidth = dtypeByteWidths[dtype] {
                    let (expectedBytes, overflow) = elementCount.multipliedReportingOverflow(by: byteWidth)
                    guard !overflow, end - start == expectedBytes else {
                        throw SoundIsolationError.unsupportedCheckpoint(
                            "\(name) is not a valid safetensors file: tensor \(tensorName) byte length does not match its shape."
                        )
                    }
                }
                if end > start {
                    nonemptyRanges.append((start: start, end: end, name: tensorName))
                }
            }
            nonemptyRanges.sort { lhs, rhs in
                lhs.start != rhs.start ? lhs.start < rhs.start : lhs.end < rhs.end
            }
            for index in nonemptyRanges.indices.dropFirst() {
                let previous = nonemptyRanges[index - 1]
                let current = nonemptyRanges[index]
                guard previous.end <= current.start else {
                    throw SoundIsolationError.unsupportedCheckpoint(
                        "\(name) is not a valid safetensors file: tensor \(current.name) overlaps \(previous.name)."
                    )
                }
            }
        }

        private nonisolated static func nonNegativeInt64(_ number: NSNumber) -> Int64? {
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return nil }
            let value = number.int64Value
            guard value >= 0, Double(value) == number.doubleValue else { return nil }
            return value
        }

        /// Loads a checkpoint from a file URL by reading its bytes through a checked file handle.
        ///
        /// - Throws: A ``SoundIsolationError`` when the file is not a checkpoint that the package runs
        ///   or changes while it is read, or an I/O or MLX error when the file cannot be read.
        convenience init(contentsOf url: URL) throws {
            guard let identity = InworldAssetStore.fileIdentity(url) else {
                throw SoundIsolationError.assetsUnavailable("The Inworld checkpoint is not at \(url.path).")
            }
            let data = try Self.readVerifiedData(from: url, matching: identity)
            try self.init(data: data, name: url.lastPathComponent)
        }

        /// Reads at most `expectedIdentity.size` bytes through one non-blocking file descriptor whose identity
        /// matches `expectedIdentity` both before and after reading.
        ///
        /// Enforces `maximumByteCount` before allocating, opens with `O_NONBLOCK` so a swap to a FIFO cannot
        /// block indefinitely, rejects non-regular files via `fstat`, and probes for EOF so a growing file fails.
        nonisolated static func readVerifiedData(
            from url: URL,
            matching expectedIdentity: InworldAssetStore.FileIdentity,
            maximumByteCount: Int64 = maximumCheckpointByteCount,
            afterOpen: (@Sendable () -> Void)? = nil,
            afterFirstCheck: (@Sendable () -> Void)? = nil,
            afterRead: (@Sendable () -> Void)? = nil
        ) throws -> Data {
            try Task.checkCancellation()
            guard expectedIdentity.size > 0, expectedIdentity.size <= maximumByteCount else {
                throw SoundIsolationError.unsupportedCheckpoint(
                    "\(url.lastPathComponent) is \(expectedIdentity.size) bytes; checkpoints must be between 1 and \(maximumByteCount) bytes."
                )
            }
            return try InworldAssetStore.withOpenRegularFile(at: url, afterOpen: afterOpen) { fd, before in
                guard before == expectedIdentity else {
                    throw SoundIsolationError.assetVerificationFailed(
                        "The checkpoint file \(url.lastPathComponent) changed before it was read."
                    )
                }
                afterFirstCheck?()
                var data = Data(capacity: Int(expectedIdentity.size))
                let totalRead = try InworldAssetStore.readBounded(
                    descriptor: fd,
                    expectedSize: expectedIdentity.size,
                    chunkSize: 4 << 20,
                    url: url
                ) { chunk in
                    if let base = chunk.baseAddress {
                        data.append(base.assumingMemoryBound(to: UInt8.self), count: chunk.count)
                    }
                }
                afterRead?()
                guard InworldAssetStore.fileIdentity(descriptor: fd) == expectedIdentity,
                    totalRead == expectedIdentity.size
                else {
                    throw SoundIsolationError.assetVerificationFailed(
                        "The checkpoint file \(url.lastPathComponent) changed while it was read."
                    )
                }
                return data
            }
        }

        // The last owner can be on any thread.
        // An isolated deinitializer releases the compiled function and the weights on the thread of `InworldDevice`,
        // where MLX traced the function, and in turn with the renders of other runtimes.
        isolated deinit {
            BufferCacheLimit.release()
        }

        /// Returns the isolated voice of mono samples at ``sampleRate``, with the same length.
        ///
        /// MLX stops the process for an error outside an error scope,
        /// so the network, the evaluation, and the read of the result all run in one.
        ///
        /// - Parameters:
        ///   - samples: One window, or a whole clip that is shorter than a window.
        ///   - policy: The voices to keep, or `nil` for the checkpoint's default.
        /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/backendFailure``
        ///   when MLX reports an error,
        ///   or ``SoundIsolationError/Kind/unsupportedConfiguration`` when the checkpoint does not have the policy.
        func render(_ samples: [Float], policy: InworldSoundIsolationModel.Policy? = nil) throws -> [Float] {
            var forward = forward
            if let policy {
                guard let policyForward = policyForwards[policy] else {
                    throw InworldSoundIsolationModel.unsupportedPolicy(policy)
                }
                forward = policyForward
            }
            do {
                return try Device.withDefaultDevice(.gpu) {
                    try withError { error in
                        let voice = forward(MLXArray(samples, [1, samples.count]))
                        // The array of a failed operation cannot be evaluated or read.
                        try error.check()
                        try checkedEval(voice)
                        return voice.asArray(Float.self)
                    }
                }
            } catch {
                throw isolationError(error)
            }
        }

        /// Returns to the system the GPU buffers that MLX keeps for reuse.
        func releaseBuffers() {
            Memory.clearCache()
        }
    }

    /// Limits MLX's cache of free GPU buffers while a runtime is loaded.
    ///
    /// MLX keeps the buffers that a computation frees, up to a limit that is its memory limit by default.
    /// On an M4 Max with 36 GB on 2026-11-20, one minute of audio had a peak memory footprint of 5.5 GB with that default,
    /// 4.3 GB and 3 percent more time with a limit of 512 MB, and 2.5 GB and 35 percent more time with no cache.
    /// The limit is one setting for the process, so the package lowers it only while a runtime is loaded,
    /// and then puts back the limit that it found.
    private enum BufferCacheLimit {
        static let byteCount = 512 << 20

        private struct State {
            var users = 0
            var previous: Int?
        }

        private static let state = Mutex(State())

        static func acquire() {
            state.withLock { state in
                state.users += 1
                guard state.users == 1 else { return }
                let current = Memory.cacheLimit
                if current > byteCount {
                    state.previous = current
                    Memory.cacheLimit = byteCount
                }
            }
        }

        static func release() {
            state.withLock { state in
                state.users -= 1
                guard state.users == 0 else { return }
                // Leave a limit that the app set in the meantime as it is.
                if let previous = state.previous, Memory.cacheLimit == byteCount {
                    Memory.cacheLimit = previous
                }
                state.previous = nil
                Memory.clearCache()
            }
        }
    }

    extension InworldRuntime {
        /// The runtime of one checkpoint file, while a stream uses it, and the load that callers share.
        private struct Entry {
            weak var runtime: InworldRuntime?
            let load = SharedWork<InworldRuntime>()
            /// Callers that have selected this entry under the table lock and have not yet returned or thrown.
            var reservations = 0

            var isIdle: Bool {
                runtime == nil && reservations == 0 && !load.isRunning && load.callerCount == 0
            }
        }

        /// A checkpoint file: its location and the identity of the file that is there.
        ///
        /// The identity is part of the key, so that a file which replaces another at the same location,
        /// while a stream still uses the first, gets a runtime of its own.
        private struct Key: Hashable {
            let url: URL
            let identity: InworldAssetStore.FileIdentity?
        }

        /// The table keeps one small entry for each location that the process loaded a file from,
        /// and one more for each earlier file at a location while a stream still uses it.
        private nonisolated static let entries = Mutex<[Key: Entry]>([:])

        /// Returns the runtime for a checkpoint file, which the streams that are open at the same time share.
        ///
        /// The runtime stays in memory while an executor uses it.
        /// Its weights use about 260 MB, whichever checkpoint and policy.
        /// Streams with different policies share one runtime.
        /// Callers that ask for a file that is not loaded share one load,
        /// and they wait for it without a lock.
        /// Cancelling one caller ends its wait; the load stops when no caller waits for it.
        ///
        /// - Parameters:
        ///   - url: The checkpoint file.
        ///   - expectedIdentity: When non-nil, the verified identity that the file must match before reuse or loading.
        ///   - beforeWaiting: Optional test hook run after reserving the entry and before joining `SharedWork`.
        ///   - load: Loads the file. Tests replace it.
        /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/assetVerificationFailed``
        ///   when the file does not match `expectedIdentity` or changes during the load, or the error of the load.
        nonisolated static func shared(
            contentsOf url: URL,
            expectedIdentity: InworldAssetStore.FileIdentity? = nil,
            beforeWaiting: (@Sendable () async -> Void)? = nil,
            evaluate: TensorEvaluator? = nil,
            load: (@Sendable (URL) async throws -> InworldRuntime)? = nil
        ) async throws -> InworldRuntime {
            let key = key(for: url)
            if let expectedIdentity, key.identity != expectedIdentity {
                throw SoundIsolationError.assetVerificationFailed(
                    "The checkpoint file \(url.lastPathComponent) changed after verification."
                )
            }
            let work = entries.withLock { entries in
                // Remove idle, unreserved entries across all locations so unique temporary URLs do not accumulate.
                for (other, entry) in entries where other != key && entry.isIdle {
                    entries[other] = nil
                }
                var entry = entries[key] ?? Entry()
                entry.reservations += 1
                entries[key] = entry
                return entry.load
            }
            defer {
                entries.withLock { entries in
                    guard var entry = entries[key] else { return }
                    entry.reservations = max(0, entry.reservations - 1)
                    if entry.isIdle {
                        entries[key] = nil
                    } else {
                        entries[key] = entry
                    }
                }
            }
            if let beforeWaiting {
                await beforeWaiting()
            }
            return try await work.value {
                if let expectedIdentity, Self.key(for: url).identity != expectedIdentity {
                    throw SoundIsolationError.assetVerificationFailed(
                        "The checkpoint file \(url.lastPathComponent) changed after verification."
                    )
                }
                // The work looks at the table itself.
                // A caller that looked before it waited could miss a load that ended in between,
                // and then load a second copy of the weights.
                if let loaded = entries.withLock({ $0[key]?.runtime }) { return loaded }
                let runtime: InworldRuntime
                if let load {
                    runtime = try await load(url)
                    guard Self.key(for: url) == key else {
                        throw SoundIsolationError.assetVerificationFailed(
                            "The checkpoint file \(url.lastPathComponent) changed while it was loaded."
                        )
                    }
                } else {
                    guard let identity = key.identity else {
                        throw SoundIsolationError.assetsUnavailable(
                            "The Inworld checkpoint is not at \(url.path)."
                        )
                    }
                    // Read bytes off the cooperative pool through one non-blocking descriptor checked before and after.
                    let data = try await Self.files.run {
                        try Self.readVerifiedData(from: url, matching: identity)
                    }
                    runtime = try await Self.load(data: data, name: url.lastPathComponent, evaluate: evaluate)
                }
                entries.withLock { $0[key]?.runtime = runtime }
                return runtime
            }
        }

        /// Loads a checkpoint from verified bytes on ``InworldDevice``.
        private nonisolated static func load(
            data: Data,
            name: String,
            evaluate: TensorEvaluator? = nil
        ) async throws -> InworldRuntime {
            if let evaluate {
                return try await InworldRuntime(data: data, name: name, evaluate: evaluate)
            }
            return try await InworldRuntime(data: data, name: name)
        }

        /// The number of entries in the table for the location of a file, for tests.
        nonisolated static func entryCount(at url: URL) -> Int {
            let location = key(for: url).url
            return entries.withLock { entries in entries.keys.count { $0.url == location } }
        }

        /// The total number of entries in the table across all locations, for tests.
        nonisolated static var totalEntryCount: Int {
            entries.withLock(\.count)
        }

        /// The number of callers that wait for the load of a file, for tests.
        nonisolated static func loadingCallerCount(contentsOf url: URL) -> Int {
            entries.withLock { $0[key(for: url)]?.load.callerCount ?? 0 }
        }

        private nonisolated static func key(for url: URL) -> Key {
            let file = url.resolvingSymlinksInPath().standardizedFileURL
            return Key(url: file, identity: InworldAssetStore.fileIdentity(file))
        }
    }
#endif
