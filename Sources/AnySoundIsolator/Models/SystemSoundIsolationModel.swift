import AVFoundation
import AudioToolbox

/// A model that isolates voice with the system's sound isolation audio unit.
///
/// The audio unit (`kAudioUnitSubType_AUSoundIsolation`) is part of the operating system,
/// so this model needs no download and runs offline.
/// On an Apple M4 Max, it processes a minute of mono audio in less than a second.
///
/// ```swift
/// let isolator = SoundIsolator(model: SystemSoundIsolationModel(quality: .standard))
/// ```
///
/// The model processes audio in the format that it arrives in:
///
/// - **Sample rate.** The audio unit runs at the input's sample rate.
///   The package tests 8, 16, 44.1, 48, and 96 kHz.
///   If the unit refuses a rate, isolation throws a ``SoundIsolationError`` with kind
///   ``SoundIsolationError/Kind/unsupportedAudioFormat``.
/// - **Mono and stereo.** One or two channels go to the audio unit together.
///   The unit processes two channels jointly, so the left output depends on the right input.
/// - **More channels.** With three or more channels, the model takes one channel,
///   and ``IsolationOptions/channelPolicy`` applies:
///   by default the isolator averages the channels and isolates the voice once,
///   and with ``IsolationOptions/ChannelPolicy/perChannel``
///   each channel has its own audio unit.
///
/// The audio unit delays its output by about 93 ms in high quality and 56 ms in standard quality,
/// and by more for stereo.
/// The isolator removes the delay that the unit reports.
/// The package rounds that delay to a whole frame.
/// Where the delay is not a whole number of frames,
/// such as at 44.1 kHz, or at 16 kHz with standard quality,
/// the output can be off the input's timeline by less than one frame.
///
/// The audio unit does not always give the same samples for the same audio.
/// On an Apple M4 Max with macOS 27, a buffer, a stream, and a file of the same audio gave the same samples.
/// On virtual machines with macOS 27, two runs on the same audio differed in most samples,
/// with the same length and place in time.
/// With standard quality, their levels differed by 19 percent.
/// Do not compare the model's output sample for sample.
public struct SystemSoundIsolationModel: SoundIsolationModel {
    /// The voice isolation that the audio unit performs.
    ///
    /// More qualities can be added in future minor releases, so compare values rather than switching exhaustively.
    public struct Quality: Sendable, Hashable, CustomStringConvertible {
        private enum Kind: String, Sendable, Hashable {
            case high
            case standard
        }

        private let kind: Kind

        private init(_ kind: Kind) {
            self.kind = kind
        }

        /// The name of the quality setting.
        public var description: String { kind.rawValue }

        /// The audio unit's high-quality voice model, with a delay of about 93 ms.
        public static let high = Quality(.high)

        /// The audio unit's standard voice model, with a delay of about 56 ms.
        public static let standard = Quality(.standard)

        var soundType: Int {
            switch kind {
            case .high: kAUSoundIsolationSoundType_HighQualityVoice
            case .standard: kAUSoundIsolationSoundType_Voice
            }
        }
    }

    /// A reason for which the system model is unavailable.
    ///
    /// More reasons can be added in future minor releases, so compare values rather than switching exhaustively.
    public struct UnavailableReason: Sendable, Hashable, CustomStringConvertible {
        /// A description of the reason.
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// The operating system has no sound isolation audio unit.
        public static let audioUnitNotFound = UnavailableReason("audioUnitNotFound")
    }

    /// The voice isolation that the audio unit performs.
    public let quality: Quality

    /// Creates a model.
    ///
    /// - Parameter quality: The voice isolation to perform.
    public init(quality: Quality = .high) {
        self.quality = quality
    }

    /// Whether the operating system has the sound isolation audio unit.
    public var availability: Availability<UnavailableReason> {
        SoundIsolationUnit.isInstalled ? .available : .unavailable(.audioUnitNotFound)
    }

    /// Voice only, at sample rates probed by the audio unit, with native mono and stereo support.
    public var capabilities: SoundIsolationCapabilities {
        SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .runtimeDetermined,
            nativeChannels: .range(1 ... 2),
            resamplesOtherSampleRates: false,
            supportsChannelPolicy: true
        )
    }

    /// Makes an executor that runs one audio unit at the input's sample rate.
    ///
    /// The executor takes the input's channels when there are one or two, and one channel otherwise.
    /// If a direct call to ``SoundIsolationExecutor/process(_:)`` is cancelled after the first render block
    /// has started, the audio unit has already consumed part of the input and its timeline cannot be rewound;
    /// create a new executor rather than reusing the cancelled one.
    ///
    /// - Parameter request: The sound to isolate and the format of the input.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/unavailableModel``
    ///   when the system has no audio unit, ``SoundIsolationError/Kind/unsupportedSound`` when the model does not
    ///   isolate the sound, ``SoundIsolationError/Kind/unsupportedAudioFormat`` when the unit refuses the format,
    ///   or ``SoundIsolationError/Kind/backendFailure`` with the unit's status
    ///   when the unit fails to start for a format that it accepts.
    public func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
        // The isolator checks the request before it asks; a direct caller may not.
        try request.validate(for: capabilities)
        guard SoundIsolationUnit.isInstalled else {
            throw SoundIsolationError.unavailableModel(
                "This system has no sound isolation audio unit."
            )
        }
        try Task.checkCancellation()
        // The unit takes one or two channels. For more, the isolator applies its channel policy.
        return try SystemSoundIsolationExecutor(
            sampleRate: request.sampleRate,
            channelCount: request.channelCount <= 2 ? request.channelCount : 1,
            quality: quality
        )
    }
}

/// Runs one instance of the sound isolation audio unit for one stream.
///
/// A call that throws before the unit reads the input,
/// because the input does not match the executor or the task is cancelled,
/// leaves the executor as it was.
/// The unit renders the input in blocks and checks for cancellation before each one.
/// A call that is cancelled after the first block has given part of its input to the unit,
/// which cannot be undone, so later output from the executor is not on the input's timeline.
/// Make a new executor for the rest of the stream.
actor SystemSoundIsolationExecutor: SoundIsolationExecutor {
    nonisolated let sampleRate: Double
    nonisolated let channelCount: Int
    nonisolated let latency: Int
    private let unit: SoundIsolationUnit

    /// Creates an executor.
    ///
    /// The mix is 100 percent isolated sound, because the package mixes the background itself.
    /// A test sets it to 0 to measure the unit's delay with the unprocessed input.
    init(
        sampleRate: Double,
        channelCount: Int,
        quality: SystemSoundIsolationModel.Quality,
        wetDryMixPercent: Float = 100
    ) throws {
        let unit = try SoundIsolationUnit(
            sampleRate: sampleRate,
            channelCount: channelCount,
            soundType: quality.soundType,
            wetDryMixPercent: wetDryMixPercent
        )
        self.sampleRate = sampleRate
        self.channelCount = channelCount
        self.latency = unit.latency
        self.unit = unit
    }

    func process(_ input: AudioSamples) throws -> AudioSamples {
        try unit.render(input, frameCount: input.frameCount)
    }

    /// Renders silence until the unit has returned the frames that it delayed.
    func finish() throws -> AudioSamples {
        try unit.render(AudioSamples(uncheckedChannelCount: channelCount), frameCount: latency)
    }
}
