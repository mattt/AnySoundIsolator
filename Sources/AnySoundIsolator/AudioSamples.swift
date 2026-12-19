/// Audio as one array of Float32 samples for each channel.
///
/// A ``SoundIsolationExecutor`` reads and writes this type.
/// It is a value type, so it crosses concurrency domains without a copy of an audio buffer,
/// and an engine can pass a channel to its own array type directly.
///
/// Every public value has at least one channel, and every channel has the same number of samples.
/// The public initializers validate those invariants, and ``channels`` cannot be replaced from outside the package.
public struct AudioSamples: Sendable, Equatable {
    /// The samples of each channel.
    /// Every channel has the same number of samples.
    public internal(set) var channels: [[Float]]

    /// Creates audio from the samples of each channel.
    ///
    /// - Parameter channels: The samples of each channel: at least one channel, up to 65,535,
    ///   all with the same count and representable sample count.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/invalidAudio``
    ///   when `channels` is empty, exceeds the channel limit, has unequal channel lengths,
    ///   or exceeds representable sample counts.
    public init(channels: [[Float]]) throws {
        guard (1 ... PCM.maximumChannelCount).contains(channels.count) else {
            throw SoundIsolationError.invalidAudio(
                "AudioSamples requires between 1 and \(PCM.maximumChannelCount) channels; got \(channels.count)."
            )
        }
        let expectedFrames = channels[0].count
        guard channels.allSatisfy({ $0.count == expectedFrames }) else {
            throw SoundIsolationError.invalidAudio(
                "Every channel must have the same number of samples; "
                    + "the channels have \(channels.map(\.count))."
            )
        }
        try Self.validateDimensions(channelCount: channels.count, frameCount: expectedFrames)
        self.channels = channels
    }

    /// Creates audio with no frames.
    ///
    /// - Parameter channelCount: The number of channels, between 1 and 65,535.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/invalidAudio``
    ///   when `channelCount` is outside `1 ... 65_535`.
    public init(channelCount: Int) throws {
        try Self.validateDimensions(channelCount: channelCount, frameCount: 0)
        self.channels = Array(repeating: [], count: channelCount)
    }

    /// Creates silence.
    ///
    /// - Parameters:
    ///   - channelCount: The number of channels, between 1 and 65,535.
    ///   - frameCount: The number of frames in each channel, which must be non-negative and representable.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/invalidAudio``
    ///   when `channelCount` or `frameCount` is out of range or exceeds representable allocation sizes.
    public init(channelCount: Int, frameCount: Int) throws {
        try Self.validateDimensions(channelCount: channelCount, frameCount: frameCount)
        self.channels = Array(repeating: Array(repeating: 0, count: frameCount), count: channelCount)
    }

    /// The number of channels.
    public var channelCount: Int { channels.count }

    /// The number of frames, which is the number of samples in each channel.
    public var frameCount: Int { channels.first?.count ?? 0 }

    private static func validateDimensions(channelCount: Int, frameCount: Int) throws {
        guard (1 ... PCM.maximumChannelCount).contains(channelCount) else {
            throw SoundIsolationError.invalidAudio(
                "The channel count must be between 1 and \(PCM.maximumChannelCount); got \(channelCount)."
            )
        }
        guard frameCount >= 0, frameCount <= Int(Int32.max) else {
            throw SoundIsolationError.invalidAudio(
                "The frame count must be between 0 and \(Int32.max); got \(frameCount)."
            )
        }
        let (totalSamples, samplesOverflow) = channelCount.multipliedReportingOverflow(by: frameCount)
        let (_, bytesOverflow) = totalSamples.multipliedReportingOverflow(by: MemoryLayout<Float>.stride)
        guard !samplesOverflow, !bytesOverflow, totalSamples <= Int(Int32.max) else {
            throw SoundIsolationError.invalidAudio(
                "The sample count for \(channelCount) channels and \(frameCount) frames is too large to represent."
            )
        }
    }
}

extension AudioSamples {
    /// Creates audio from channels that the caller knows to have equal lengths.
    init(equalChannels channels: [[Float]]) {
        self.channels = channels
    }

    /// Creates silence with dimensions that the caller knows are valid (including 0 channels for internal state).
    init(uncheckedChannelCount channelCount: Int, frameCount: Int = 0) {
        self.channels = Array(repeating: Array(repeating: 0, count: frameCount), count: channelCount)
    }

    /// Whether every channel has the same number of samples.
    var hasEqualChannelLengths: Bool {
        channels.allSatisfy { $0.count == frameCount }
    }

    /// Whether every sample in every channel is finite (not NaN or infinite).
    var allSamplesFinite: Bool {
        channels.allSatisfy { $0.allSatisfy(\.isFinite) }
    }

    /// Appends the frames of other audio with the same channel count.
    mutating func append(_ other: AudioSamples) {
        precondition(other.channelCount == channelCount)
        for index in channels.indices {
            channels[index].append(contentsOf: other.channels[index])
        }
    }

    /// Removes and returns frames from the start.
    mutating func removeFirst(_ count: Int) -> AudioSamples {
        let head = AudioSamples(equalChannels: channels.map { Array($0.prefix(count)) })
        for index in channels.indices {
            channels[index].removeFirst(min(count, channels[index].count))
        }
        return head
    }

    /// Returns one channel that is the average of the channels, accumulated in Double to avoid Float overflow.
    func downmixed() -> AudioSamples {
        guard channelCount > 1 else { return self }
        var sum = channels[0].map(Double.init)
        for channel in channels.dropFirst() {
            for index in sum.indices {
                sum[index] += Double(channel[index])
            }
        }
        let scale = 1.0 / Double(channelCount)
        return AudioSamples(equalChannels: [sum.map { Float($0 * scale) }])
    }

    /// Pads with silence or trims the end, so that the audio has a given number of frames.
    mutating func resize(to count: Int) {
        for index in channels.indices {
            let difference = count - channels[index].count
            if difference > 0 {
                channels[index].append(contentsOf: repeatElement(0, count: difference))
            } else if difference < 0 {
                channels[index].removeLast(-difference)
            }
        }
    }
}
