import AVFoundation

/// Isolated sound that arrives while the isolator reads a sequence of audio.
///
/// ``SoundIsolator/streamIsolation(of:options:)`` returns this type,
/// and ``SoundIsolator/streamIsolation(contentsOf:options:)`` returns an opaque sendable sequence
/// backed by this stream.
/// The stream does no work until you iterate it.
/// Each iteration makes a new iterator of the source and a new executor.
/// The stream reads one piece of the source only when it needs more input,
/// and it keeps no queue of its own.
///
/// What a second iteration reads, and what a slow consumer causes, depend on the source:
///
/// - A file stream from ``SoundIsolator/streamIsolation(contentsOf:options:)``
///   reads its file from the start in each iteration,
///   and it reads a block only when the stream asks, so nothing accumulates.
/// - An `AsyncStream` gives each element to one iteration only.
///   It keeps every element that is not read yet, without a limit,
///   unless you give it a buffering policy; with one, it drops audio.
///
/// Across all of its elements, the stream delivers exactly as many frames as the source,
/// in order and without gaps.
/// The boundaries between elements are not the boundaries between pieces of the source:
/// an engine with latency returns the first frames late, and the rest after the source ends.
///
/// To stop early, stop iterating or cancel the task.
/// A cancelled stream throws `CancellationError`,
/// also when its source ends without an error because the task is cancelled, as `AsyncStream` does.
/// An error from the source ends the stream with that error.
/// An error is the end of the stream: the iterator returns `nil` afterward
/// and does not give the engine the audio that it had not processed.
/// The one exception is an overlapping call to ``AsyncIterator/next(isolation:)`` on a copy
/// of the same iterator, which throws ``SoundIsolationError/Kind/invalidState``
/// without ending the active call or the stream.
public struct IsolationStream<Source: AsyncSequence>: AsyncSequence
where Source.Element == AudioInput {
    /// A piece of isolated sound with the input frames that it came from.
    public typealias Element = IsolatedAudio

    /// A ``SoundIsolationError``, an error from the source, or `CancellationError`.
    public typealias Failure = any Error

    let source: Source
    let model: any SoundIsolationModel
    let sound: SoundIsolator.Sound
    let options: IsolationOptions
    let capabilitiesSnapshot: SoundIsolationCapabilities?

    init(
        source: Source,
        model: any SoundIsolationModel,
        sound: SoundIsolator.Sound,
        options: IsolationOptions,
        capabilitiesSnapshot: SoundIsolationCapabilities? = nil
    ) {
        self.source = source
        self.model = model
        self.sound = sound
        self.options = options
        self.capabilitiesSnapshot = capabilitiesSnapshot
    }

    /// Creates an iterator with a new executor that reads the source from its start.
    ///
    /// Creation of both the source's iterator and the isolation pipeline is deferred until the first call to
    /// ``AsyncIterator/next(isolation:)`` passes cancellation and capability checks.
    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(
            state: AsyncIterator.State(
                sourceSequence: source,
                model: model,
                sound: sound,
                options: options,
                capabilitiesSnapshot: capabilitiesSnapshot
            )
        )
    }

    /// Reads the source and returns isolated sound as it becomes ready.
    ///
    /// Copies of one iterator share the same cursor, pipeline, and completion state.
    /// Overlapping calls to ``next(isolation:)`` on copies of the same iterator are rejected with
    /// ``SoundIsolationError/Kind/invalidState`` without interrupting the active call.
    public struct AsyncIterator: AsyncIteratorProtocol {
        /// Shared state for copies of one iterator so completion, release, and active-call guards stay in sync.
        final class State {
            var sourceSequence: Source?
            var source: Source.AsyncIterator?
            var model: (any SoundIsolationModel)?
            var capabilitiesSnapshot: SoundIsolationCapabilities?
            var validatedCapabilities: SoundIsolationCapabilities?
            let sound: SoundIsolator.Sound
            let options: IsolationOptions
            var pipeline: IsolationPipeline?
            var intake: Intake? = Intake()
            var outputFormat: AVAudioFormat?
            var ready: [IsolatedSamples] = []
            var hasStarted = false
            var isFinished = false
            var isAdvancing = false

            init(
                sourceSequence: Source,
                model: any SoundIsolationModel,
                sound: SoundIsolator.Sound,
                options: IsolationOptions,
                capabilitiesSnapshot: SoundIsolationCapabilities?
            ) {
                self.sourceSequence = sourceSequence
                self.model = model
                self.sound = sound
                self.options = options
                self.capabilitiesSnapshot = capabilitiesSnapshot
            }

            func releaseResources() {
                sourceSequence = nil
                source = nil
                model = nil
                capabilitiesSnapshot = nil
                validatedCapabilities = nil
                pipeline = nil
                intake = nil
            }
        }

        private let state: State

        init(state: State) {
            self.state = state
        }

        /// Reads the source until some isolated sound is ready, and returns it.
        ///
        /// - Parameter actor: The actor that the caller runs on.
        /// - Returns: The next piece of isolated sound, or `nil` after the last one or after an error.
        /// - Throws: A ``SoundIsolationError``, an error from the source, or `CancellationError`.
        public mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws -> IsolatedAudio? {
            guard !state.isAdvancing else {
                throw SoundIsolationError.invalidState(
                    "Overlapping calls on copies of the same IsolationStream iterator are not supported."
                )
            }
            state.isAdvancing = true
            defer { state.isAdvancing = false }

            do {
                while state.ready.isEmpty {
                    guard !state.isFinished else {
                        state.outputFormat = nil
                        return nil
                    }
                    try Task.checkCancellation()
                    if !state.hasStarted {
                        guard let model = state.model else {
                            state.isFinished = true
                            state.releaseResources()
                            state.outputFormat = nil
                            return nil
                        }
                        let capabilities = state.capabilitiesSnapshot ?? model.capabilities
                        guard capabilities.sounds.contains(state.sound) else {
                            throw SoundIsolationError.unsupportedSound(
                                "The model does not isolate \(state.sound.rawValue)."
                            )
                        }
                        state.validatedCapabilities = capabilities
                        state.hasStarted = true
                        state.pipeline = IsolationPipeline(
                            model: model,
                            sound: state.sound,
                            options: state.options,
                            capabilities: capabilities
                        )
                        if let fileBuffers = state.sourceSequence as? AudioFileBuffers {
                            state.source =
                                fileBuffers.makeAsyncIterator(sound: state.sound, capabilities: capabilities)
                                as? Source.AsyncIterator
                        } else {
                            state.source = state.sourceSequence?.makeAsyncIterator()
                        }
                        state.sourceSequence = nil
                        state.model = nil
                        state.capabilitiesSnapshot = nil
                    }
                    let input = try await state.source?.next(isolation: actor)
                    // A source such as `AsyncStream` returns `nil` when its task is cancelled.
                    // That is not the end of the input, so do not flush the engine.
                    try Task.checkCancellation()
                    if let input {
                        guard var currentIntake = state.intake, let pipeline = state.pipeline else {
                            state.isFinished = true
                            state.releaseResources()
                            state.outputFormat = nil
                            return nil
                        }
                        if currentIntake.format == nil, let capabilities = state.validatedCapabilities {
                            try SoundIsolationRequest(
                                sound: state.sound,
                                sampleRate: input.storage.format.sampleRate,
                                channelCount: Int(input.storage.format.channelCount)
                            ).validate(for: capabilities)
                        }
                        let samples = try currentIntake.samples(from: input.storage)
                        state.intake = currentIntake
                        state.outputFormat = currentIntake.format
                        let sampleRate = input.storage.format.sampleRate
                        state.ready = try await pipeline.process(samples, sampleRate: sampleRate)
                    } else {
                        state.isFinished = true
                        let tail = try await state.pipeline?.finish() ?? []
                        state.releaseResources()
                        // A zero-latency engine can return no tail after the task was cancelled in `finish()`.
                        try Task.checkCancellation()
                        state.ready = tail
                    }
                }
                // The engine can take a long time, so check again before delivery.
                try Task.checkCancellation()
                guard let format = state.outputFormat else { return nil }
                let piece = state.ready.removeFirst()
                if state.isFinished && state.ready.isEmpty {
                    state.outputFormat = nil
                }
                return try IsolatedAudio(piece, format: format)
            } catch {
                // A failure is the end of the stream.
                state.isFinished = true
                state.ready = []
                state.outputFormat = nil
                state.releaseResources()
                throw error
            }
        }
    }
}

extension IsolationStream: Sendable where Source: Sendable {}

extension IsolatedAudio {
    /// Makes buffers from samples in a deinterleaved Float32 format.
    init(_ samples: IsolatedSamples, format: AVAudioFormat) throws {
        for (sourceChannel, isolatedChannel) in zip(samples.source.channels, samples.isolated.channels) {
            for (sourceSample, isolatedSample) in zip(sourceChannel, isolatedChannel) {
                guard (sourceSample - isolatedSample).isFinite else {
                    throw SoundIsolationError.invalidResult(
                        "The background difference between source and isolated samples overflowed."
                    )
                }
            }
        }
        self.init(
            owning: try PCM.buffer(from: samples.isolated, format: format),
            source: try PCM.buffer(from: samples.source, format: format),
            framePosition: AVAudioFramePosition(samples.position)
        )
    }
}
