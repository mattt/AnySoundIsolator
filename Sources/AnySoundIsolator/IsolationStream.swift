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

    /// Creates an iterator with a new executor that reads the source from its start.
    ///
    /// Creation of the source's iterator is deferred until the first call to ``AsyncIterator/next(isolation:)``
    /// passes cancellation and capability checks.
    public func makeAsyncIterator() -> AsyncIterator {
        AsyncIterator(
            sourceSequence: source,
            model: model,
            sound: sound,
            pipeline: IsolationPipeline(model: model, sound: sound, options: options)
        )
    }

    /// Reads the source and returns isolated sound as it becomes ready.
    public struct AsyncIterator: AsyncIteratorProtocol {
        private var sourceSequence: Source?
        private var source: Source.AsyncIterator?
        private var model: (any SoundIsolationModel)?
        private var validatedCapabilities: SoundIsolationCapabilities?
        private let sound: SoundIsolator.Sound
        private var pipeline: IsolationPipeline?
        private var intake: Intake? = Intake()
        private var outputFormat: AVAudioFormat?
        private var ready: [IsolatedSamples] = []
        private var hasValidated = false
        private var isFinished = false

        init(
            sourceSequence: Source,
            model: any SoundIsolationModel,
            sound: SoundIsolator.Sound,
            pipeline: IsolationPipeline
        ) {
            self.sourceSequence = sourceSequence
            self.model = model
            self.sound = sound
            self.pipeline = pipeline
        }

        private mutating func releaseResources() {
            sourceSequence = nil
            source = nil
            model = nil
            validatedCapabilities = nil
            pipeline = nil
            intake = nil
        }

        /// Reads the source until some isolated sound is ready, and returns it.
        ///
        /// - Parameter actor: The actor that the caller runs on.
        /// - Returns: The next piece of isolated sound, or `nil` after the last one or after an error.
        /// - Throws: A ``SoundIsolationError``, an error from the source, or `CancellationError`.
        public mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws -> IsolatedAudio? {
            do {
                while ready.isEmpty {
                    guard !isFinished else {
                        outputFormat = nil
                        return nil
                    }
                    try Task.checkCancellation()
                    if !hasValidated {
                        try model?.validateSound(sound)
                        validatedCapabilities = model?.capabilities
                        hasValidated = true
                        source = sourceSequence?.makeAsyncIterator()
                        sourceSequence = nil
                        model = nil
                    }
                    let input = try await source?.next(isolation: actor)
                    // A source such as `AsyncStream` returns `nil` when its task is cancelled.
                    // That is not the end of the input, so do not flush the engine.
                    try Task.checkCancellation()
                    if let input {
                        guard var currentIntake = intake, let pipeline else {
                            isFinished = true
                            releaseResources()
                            outputFormat = nil
                            return nil
                        }
                        if currentIntake.format == nil, let capabilities = validatedCapabilities {
                            try SoundIsolationRequest(
                                sound: sound,
                                sampleRate: input.storage.format.sampleRate,
                                channelCount: Int(input.storage.format.channelCount)
                            ).validate(for: capabilities)
                        }
                        let samples = try currentIntake.samples(from: input.storage)
                        intake = currentIntake
                        outputFormat = currentIntake.format
                        let sampleRate = input.storage.format.sampleRate
                        ready = try await pipeline.process(samples, sampleRate: sampleRate)
                    } else {
                        isFinished = true
                        let tail = try await pipeline?.finish() ?? []
                        releaseResources()
                        // A zero-latency engine can return no tail after the task was cancelled in `finish()`.
                        try Task.checkCancellation()
                        ready = tail
                    }
                }
                // The engine can take a long time, so check again before delivery.
                try Task.checkCancellation()
                guard let format = outputFormat else { return nil }
                let piece = ready.removeFirst()
                if isFinished && ready.isEmpty {
                    outputFormat = nil
                }
                return try IsolatedAudio(piece, format: format)
            } catch {
                // A failure is the end of the stream.
                isFinished = true
                ready = []
                outputFormat = nil
                releaseResources()
                throw error
            }
        }
    }
}

extension IsolationStream: Sendable where Source: Sendable {}

extension IsolatedAudio {
    /// Makes buffers from samples in a deinterleaved Float32 format.
    init(_ samples: IsolatedSamples, format: AVAudioFormat) throws {
        self.init(
            owning: try PCM.buffer(from: samples.isolated, format: format),
            source: try PCM.buffer(from: samples.source, format: format),
            framePosition: AVAudioFramePosition(samples.position)
        )
    }
}
