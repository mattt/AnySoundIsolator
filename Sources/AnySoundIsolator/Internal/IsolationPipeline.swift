/// Isolated audio and the input frames that it came from.
struct IsolatedSamples: Sendable {
    var isolated: AudioSamples
    var source: AudioSamples
    /// The position of the first frame on the input's timeline.
    var position: Int
}

/// Runs the executors of one stream and keeps the package's contract:
/// the output has the input's sample rate, channel count, and length,
/// and each output frame is at the position of the input frame that it came from.
///
/// The pipeline converts between the input's format and each executor's format,
/// removes each executor's latency, and pads or trims the end of the output.
actor IsolationPipeline {
    /// One executor and the channels of the input that it processes.
    private struct Lane {
        let executor: any SoundIsolationExecutor
        let channels: Range<Int>
        /// Whether the executor takes the average of the lane's channels
        /// and its one channel of output goes to each of them.
        let downmixes: Bool
        /// Resamples the input to the executor's rate, when the rates differ.
        let intoExecutor: StreamResampler?
        /// Resamples the executor's output to the input's rate.
        let fromExecutor: StreamResampler?
        /// The frames of latency still to remove from the executor's output.
        var latencyRemaining: Int
        /// Aligned output at the input's rate that is not yet delivered.
        var ready: AudioSamples
    }

    private let model: any SoundIsolationModel
    private let sound: SoundIsolator.Sound
    private let options: IsolationOptions
    private let capabilitiesSnapshot: SoundIsolationCapabilities?
    private var sampleRate: Double = 0
    private var lanes: [Lane] = []
    /// Input frames that have no output yet.
    private var pendingSource = AudioSamples(uncheckedChannelCount: 0)
    private var received = 0
    private var delivered = 0
    private var isFinished = false

    init(
        model: any SoundIsolationModel,
        sound: SoundIsolator.Sound,
        options: IsolationOptions,
        capabilities: SoundIsolationCapabilities? = nil
    ) {
        self.model = model
        self.sound = sound
        self.options = options
        self.capabilitiesSnapshot = capabilities
    }

    /// Takes the next frames of the input and returns the output that is ready.
    func process(_ input: AudioSamples, sampleRate: Double) async throws -> [IsolatedSamples] {
        guard !isFinished else {
            throw SoundIsolationError.invalidState("The stream already finished.")
        }
        do {
            if lanes.isEmpty {
                try await configure(sampleRate: sampleRate, channelCount: input.channelCount)
            }
            guard sampleRate == self.sampleRate, input.channelCount == pendingSource.channelCount else {
                throw SoundIsolationError.invalidAudio("The format of the input changed during the stream.")
            }
            guard input.frameCount > 0 else { return [] }
            pendingSource.append(input)
            received += input.frameCount
            for index in lanes.indices {
                try Task.checkCancellation()
                var samples = AudioSamples(equalChannels: Array(input.channels[lanes[index].channels]))
                if lanes[index].downmixes {
                    samples = samples.downmixed()
                }
                if let resampler = lanes[index].intoExecutor {
                    samples = try resampler.convert(samples)
                    guard samples.allSamplesFinite else {
                        throw SoundIsolationError.invalidResult("Resampling produced NaN or infinite samples.")
                    }
                }
                try await run(samples, lane: index)
            }
            return deliver()
        } catch {
            release()
            throw error
        }
    }

    /// Ends the input and returns the rest of the output.
    func finish() async throws -> [IsolatedSamples] {
        guard !isFinished else { return [] }
        defer { release() }
        for index in lanes.indices {
            try Task.checkCancellation()
            if let resampler = lanes[index].intoExecutor {
                let flushed = try resampler.finish()
                guard flushed.allSamplesFinite else {
                    throw SoundIsolationError.invalidResult("Resampling produced NaN or infinite samples.")
                }
                try await run(flushed, lane: index)
            }
            let executor = lanes[index].executor
            let tail: AudioSamples
            do {
                tail = try await executor.finish()
            } catch {
                throw isolationError(error)
            }
            try accept(tail, lane: index)
            if let resampler = lanes[index].fromExecutor {
                let flushedOutput = try resampler.finish()
                guard flushedOutput.allSamplesFinite else {
                    throw SoundIsolationError.invalidResult("Resampling produced NaN or infinite samples.")
                }
                lanes[index].ready.append(flushedOutput)
            }
            // The contract fixes the length; an engine's own rounding does not change it.
            lanes[index].ready.resize(to: received - delivered)
        }
        return deliver()
    }

    private func release() {
        isFinished = true
        lanes = []
        pendingSource = AudioSamples(uncheckedChannelCount: 0)
    }

    private func configure(sampleRate: Double, channelCount: Int) async throws {
        let capabilities = capabilitiesSnapshot ?? model.capabilities
        let request = SoundIsolationRequest(sound: sound, sampleRate: sampleRate, channelCount: channelCount)
        try request.validate(for: capabilities)
        _ = try PCM.floatFormat(sampleRate: sampleRate, channelCount: channelCount)

        // Create and validate the first executor before creating remaining per-channel executors.
        try Task.checkCancellation()
        let first: any SoundIsolationExecutor
        do {
            first = try await model.makeExecutor(for: request)
        } catch {
            throw isolationError(error)
        }

        let usesPerChannel =
            first.channelCount == 1
            && channelCount > 1
            && capabilities.supportsChannelPolicy
            && options.channelPolicy == .perChannel
        let firstChannels = usesPerChannel ? 0 ..< 1 : 0 ..< channelCount
        var lanes = [
            try makeLane(
                for: first,
                channels: firstChannels,
                inputSampleRate: sampleRate,
                inputChannelCount: channelCount,
                capabilities: capabilities
            )
        ]

        if usesPerChannel {
            for index in 1 ..< channelCount {
                try Task.checkCancellation()
                let executor: any SoundIsolationExecutor
                do {
                    executor = try await model.makeExecutor(for: request)
                } catch {
                    throw isolationError(error)
                }
                guard executor.channelCount == 1 else {
                    throw SoundIsolationError.invalidResult(
                        "The executor takes \(executor.channelCount) channels; per-channel isolation requires 1."
                    )
                }
                lanes.append(
                    try makeLane(
                        for: executor,
                        channels: index ..< index + 1,
                        inputSampleRate: sampleRate,
                        inputChannelCount: channelCount,
                        capabilities: capabilities
                    )
                )
            }
        }

        self.sampleRate = sampleRate
        self.pendingSource = AudioSamples(uncheckedChannelCount: channelCount)
        self.lanes = lanes
    }

    private func makeLane(
        for executor: any SoundIsolationExecutor,
        channels: Range<Int>,
        inputSampleRate: Double,
        inputChannelCount: Int,
        capabilities: SoundIsolationCapabilities
    ) throws -> Lane {
        guard executor.sampleRate.isFinite, executor.sampleRate > 0,
            executor.sampleRate <= PCM.maximumSampleRate,
            (1 ... PCM.maximumChannelCount).contains(executor.channelCount),
            executor.latency >= 0
        else {
            throw SoundIsolationError.invalidResult(
                "The executor reports \(executor.channelCount) channels at \(executor.sampleRate) Hz "
                    + "and a latency of \(executor.latency) frames."
            )
        }
        if capabilities.nativeSampleRates.supportsNatively(executor.sampleRate) == false {
            throw SoundIsolationError.invalidResult(
                "The executor runs at \(executor.sampleRate) Hz, which contradicts the model's declared native sample rates."
            )
        }
        if capabilities.nativeChannels.supportsNatively(executor.channelCount) == false {
            throw SoundIsolationError.invalidResult(
                "The executor takes \(executor.channelCount) channels, which contradicts the model's declared native channels."
            )
        }
        let downmixes = executor.channelCount == 1 && channels.count > 1
        if downmixes {
            guard capabilities.supportsChannelPolicy else {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "The model does not support \(inputChannelCount)-channel input."
                )
            }
        } else if executor.channelCount != channels.count {
            // If native channel support was unknown ahead of time, report an unsupported format;
            // if the model declared native support for this channel count, the executor broke its contract.
            if capabilities.nativeChannels.supportsNatively(inputChannelCount) == nil {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "The executor takes \(executor.channelCount) channels, and the input has \(inputChannelCount)."
                )
            }
            throw SoundIsolationError.invalidResult(
                "The executor takes \(executor.channelCount) channels, and the input has \(inputChannelCount)."
            )
        }

        let resamples = executor.sampleRate != inputSampleRate
        if resamples && !capabilities.resamplesOtherSampleRates {
            throw SoundIsolationError.unsupportedAudioFormat(
                "The model runs at \(executor.sampleRate) Hz and does not resample \(inputSampleRate) Hz input."
            )
        }

        return Lane(
            executor: executor,
            channels: channels,
            downmixes: downmixes,
            intoExecutor: resamples
                ? try StreamResampler(
                    from: inputSampleRate,
                    to: executor.sampleRate,
                    channelCount: executor.channelCount
                ) : nil,
            fromExecutor: resamples
                ? try StreamResampler(
                    from: executor.sampleRate,
                    to: inputSampleRate,
                    channelCount: executor.channelCount
                ) : nil,
            latencyRemaining: executor.latency,
            ready: AudioSamples(uncheckedChannelCount: executor.channelCount)
        )
    }

    /// Gives audio at the executor's rate to a lane's executor and keeps its output.
    private func run(_ samples: AudioSamples, lane index: Int) async throws {
        guard samples.frameCount > 0 else { return }
        let executor = lanes[index].executor
        let output: AudioSamples
        do {
            output = try await executor.process(samples)
        } catch {
            throw isolationError(error)
        }
        try accept(output, lane: index)
    }

    /// Removes the latency from an executor's output and converts it to the input's rate.
    private func accept(_ output: AudioSamples, lane index: Int) throws {
        let expected = lanes[index].executor.channelCount
        guard output.channelCount == expected else {
            throw SoundIsolationError.invalidResult(
                "The executor returned \(output.channelCount) channels instead of \(expected)."
            )
        }
        // `AudioSamples.channels` is a public property that an executor can change,
        // so check the lengths before any copy reads a channel by the length of the first.
        guard output.hasEqualChannelLengths else {
            throw SoundIsolationError.invalidResult(
                "The executor returned channels with \(output.channels.map(\.count)) samples, which are not equal."
            )
        }
        guard output.allSamplesFinite else {
            throw SoundIsolationError.invalidResult("The executor returned NaN or infinite samples.")
        }
        var output = output
        let dropped = min(lanes[index].latencyRemaining, output.frameCount)
        if dropped > 0 {
            _ = output.removeFirst(dropped)
            lanes[index].latencyRemaining -= dropped
        }
        if let resampler = lanes[index].fromExecutor {
            output = try resampler.convert(output)
            guard output.allSamplesFinite else {
                throw SoundIsolationError.invalidResult("Resampling produced NaN or infinite samples.")
            }
        }
        lanes[index].ready.append(output)
    }

    /// Returns the output frames that every lane has, with the input frames at the same position.
    private func deliver() -> [IsolatedSamples] {
        let available = lanes.map(\.ready.frameCount).min() ?? 0
        let count = min(available, received - delivered)
        guard count > 0 else { return [] }
        var isolated: [[Float]] = []
        for index in lanes.indices {
            let ready = lanes[index].ready.removeFirst(count).channels
            // The one channel that came from a downmix goes to each channel of the output.
            isolated +=
                lanes[index].downmixes
                ? Array(repeating: ready[0], count: lanes[index].channels.count) : ready
        }
        let piece = IsolatedSamples(
            isolated: AudioSamples(equalChannels: isolated),
            source: pendingSource.removeFirst(count),
            position: delivered
        )
        delivered += count
        return [piece]
    }
}
