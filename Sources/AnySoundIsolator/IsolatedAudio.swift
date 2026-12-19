import AVFoundation
import Accelerate
import CoreMedia

/// A piece of isolated sound, with the input frames that it came from.
///
/// ``buffer`` and ``source`` have the same format and the same number of frames,
/// and frame `n` of one corresponds to frame `n` of the other.
/// Both are deinterleaved Float32 audio with the input's sample rate and channel count.
///
/// Because the two buffers match frame for frame,
/// the sound that the isolator removed is ``source`` minus ``buffer``,
/// and a mix of the isolated sound with some of that background is a crossfade
/// between ``buffer`` and ``source``.
/// ``background()`` and ``mixed(backgroundLevel:)`` compute them.
///
/// These relations hold in every channel, whatever the ``IsolationOptions/channelPolicy``.
/// After a downmix, ``buffer`` has the same samples in every channel,
/// and the background keeps the differences between the channels of ``source``.
///
/// The value keeps its buffers private: the package makes them, or the initializer copies yours,
/// and the package does not change them afterward.
/// Reading ``buffer`` or ``source`` returns an independent copy,
/// so tasks can share an `IsolatedAudio` value and modify the buffers they obtain without racing.
public struct IsolatedAudio: @unchecked Sendable {
    /// The package's private immutable isolated buffer.
    let isolatedStorage: AVAudioPCMBuffer

    /// The package's private immutable source buffer.
    let sourceStorage: AVAudioPCMBuffer

    /// An independent copy of the isolated sound.
    public var buffer: AVAudioPCMBuffer {
        PCM.copy(of: isolatedStorage)
    }

    /// An independent copy of the input frames that ``buffer`` was isolated from.
    public var source: AVAudioPCMBuffer {
        PCM.copy(of: sourceStorage)
    }

    /// The position of the first frame on the input's timeline,
    /// counted in frames from the start of the stream or file.
    public let framePosition: AVAudioFramePosition

    /// Creates a piece of isolated sound with copies of two buffers.
    ///
    /// Both buffers must hold deinterleaved Float32 audio
    /// with the same sample rate, channel count, and length.
    /// The initializer copies the samples, so the caller can reuse the buffers afterward.
    init(buffer: AVAudioPCMBuffer, source: AVAudioPCMBuffer, framePosition: AVAudioFramePosition) {
        self.init(owning: PCM.copy(of: buffer), source: PCM.copy(of: source), framePosition: framePosition)
    }

    /// Wraps buffers that the package made and that nothing else holds.
    init(owning buffer: AVAudioPCMBuffer, source: AVAudioPCMBuffer, framePosition: AVAudioFramePosition) {
        precondition(
            buffer.frameLength == source.frameLength && buffer.format.channelCount == source.format.channelCount,
            "The isolated sound and its source must have the same length and channel count."
        )
        precondition(
            buffer.format.sampleRate == source.format.sampleRate,
            "The isolated sound and its source must have the same sample rate."
        )
        for format in [buffer.format, source.format] {
            precondition(
                format.commonFormat == .pcmFormatFloat32 && (!format.isInterleaved || format.channelCount == 1),
                "The buffers must hold deinterleaved Float32 samples."
            )
        }
        self.isolatedStorage = buffer
        self.sourceStorage = source
        self.framePosition = framePosition
    }

    /// The time range of this piece on the input's timeline.
    ///
    /// With a sample rate that is a whole number, the times are exact.
    /// With another rate, each time is rounded to a nanosecond from its frame position,
    /// so the error does not grow with the length of the recording,
    /// and each piece starts where the piece before it ends.
    public var timeRange: CMTimeRange {
        let sampleRate = isolatedStorage.format.sampleRate
        // A position is any 64-bit value, so the end stops at the largest one.
        let (sum, overflows) = framePosition.addingReportingOverflow(
            AVAudioFramePosition(isolatedStorage.frameLength)
        )
        return CMTimeRange(
            start: Self.time(ofFrame: framePosition, sampleRate: sampleRate),
            end: Self.time(ofFrame: overflows ? .max : sum, sampleRate: sampleRate)
        )
    }

    /// The time of a frame position at a sample rate.
    private static func time(ofFrame frame: AVAudioFramePosition, sampleRate: Double) -> CMTime {
        if sampleRate == sampleRate.rounded(), sampleRate >= 1, sampleRate <= Double(Int32.max) {
            return CMTime(value: frame, timescale: CMTimeScale(sampleRate))
        }
        return CMTime(seconds: Double(frame) / sampleRate, preferredTimescale: 1_000_000_000)
    }

    /// Returns the sound that the isolator removed, which is the source minus the isolated sound.
    ///
    /// - Returns: A new buffer in the format of ``buffer``.
    public func background() -> AVAudioPCMBuffer {
        mixed(backgroundLevel: 1, isolatedLevel: 0)
    }

    /// Returns the isolated sound with some of the background mixed back in.
    ///
    /// A level of 0 gives the isolated sound alone, and a level of 1 gives the source.
    /// The result is `(1 - level) * buffer + level * source`.
    ///
    /// - Parameter backgroundLevel: The gain of the background, from 0 through 1.
    /// - Returns: A new buffer in the format of ``buffer``.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/unsupportedConfiguration``
    ///   when `backgroundLevel` is not finite or lies outside `0 ... 1`.
    public func mixed(backgroundLevel: Float) throws -> AVAudioPCMBuffer {
        guard backgroundLevel.isFinite, (0 ... 1).contains(backgroundLevel) else {
            throw SoundIsolationError.unsupportedConfiguration(
                "The background level must be finite and between 0 and 1; got \(backgroundLevel)."
            )
        }
        return mixed(backgroundLevel: backgroundLevel, isolatedLevel: 1)
    }

    /// Returns `isolatedLevel * buffer + backgroundLevel * (source - buffer)`.
    private func mixed(backgroundLevel: Float, isolatedLevel: Float) -> AVAudioPCMBuffer {
        let frameCount = vDSP_Length(isolatedStorage.frameLength)
        guard
            let result = AVAudioPCMBuffer(
                pcmFormat: isolatedStorage.format,
                frameCapacity: max(isolatedStorage.frameLength, 1)
            ),
            let isolated = isolatedStorage.floatChannelData,
            let original = sourceStorage.floatChannelData,
            let output = result.floatChannelData
        else {
            preconditionFailure("An audio buffer could not be allocated.")
        }
        result.frameLength = isolatedStorage.frameLength
        var sourceGain = backgroundLevel
        var isolatedGain = isolatedLevel - backgroundLevel
        for channel in 0 ..< Int(isolatedStorage.format.channelCount) {
            vDSP_vsmsma(
                original[channel],
                1,
                &sourceGain,
                isolated[channel],
                1,
                &isolatedGain,
                output[channel],
                1,
                frameCount
            )
        }
        return result
    }
}
