/// A type that describes a sound isolation engine and makes an executor for each stream.
///
/// A ``SoundIsolator`` works with any conforming type.
/// The package has ``SystemSoundIsolationModel``,
/// and with the `MLX` package trait it has `InworldSoundIsolationModel`, which downloads its weights.
/// Your own model conforms in the same way, whether it runs on the device or calls a hosted service:
///
/// - A model that needs files reports them in ``availability``
///   and returns a request from ``assetInstallationRequest()``.
///   It never downloads in ``makeExecutor(for:)``.
/// - A model for a hosted service keeps its credentials and its `URLSession`,
///   and its executor sends audio in ``SoundIsolationExecutor/process(_:)``.
///
/// A model is a value that is cheap to create.
/// Creating a model does not load weights or use the network.
///
/// Unlike AnyLanguageModel's `LanguageModel`, which defines separate response and streaming methods
/// to support structured output decoding and non-streaming requests,
/// sound isolation uses one ``SoundIsolationExecutor`` for both buffered and streaming operations.
/// Every isolation call processes frame-aligned PCM audio in blocks and flushes remaining latency in
/// ``SoundIsolationExecutor/finish()``, so single-buffer isolation simply feeds one block and finishes.
public protocol SoundIsolationModel: Sendable {
    /// The reasons for which this model can be unavailable.
    associatedtype UnavailableReason

    /// Whether the model is ready to isolate sound.
    var availability: Availability<UnavailableReason> { get }

    /// The sounds, native audio format rules, and automatic conversions that the model supports.
    ///
    /// The default accepts voice, leaves native sample rates and channels to be determined at run time,
    /// and enables automatic resampling and channel policy conversions.
    var capabilities: SoundIsolationCapabilities { get }

    /// Returns a request that installs the model's assets,
    /// or `nil` when the model needs none or they are installed.
    ///
    /// The default implementation returns `nil`.
    ///
    /// - Throws: A ``SoundIsolationError`` when the model cannot run on this device.
    func assetInstallationRequest() async throws -> AssetInstallationRequest?

    /// Makes an executor for one stream of audio.
    ///
    /// The executor chooses the sample rate and channel count that it works in.
    /// If they differ from the request, the isolator converts the audio.
    /// It resamples to and from the executor's rate.
    /// When the executor takes one channel and the input has more,
    /// ``IsolationOptions/channelPolicy`` decides what the executor receives:
    /// the average of the channels, which is the default,
    /// or one channel, in which case the isolator calls this method once for each channel.
    /// An executor never sees which of the two it serves.
    ///
    /// - Parameter request: The sound to isolate and the format of the input.
    /// - Returns: An executor with no audio in it.
    /// - Throws: A ``SoundIsolationError`` when the model cannot serve the request.
    func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor
}

extension SoundIsolationModel {
    /// Voice only, with runtime-determined native format and automatic resampling and channel policy conversions.
    public var capabilities: SoundIsolationCapabilities { SoundIsolationCapabilities() }

    /// Returns `nil`, for a model that needs no assets.
    public func assetInstallationRequest() async throws -> AssetInstallationRequest? { nil }

    /// Whether the model is ready to isolate sound.
    public var isAvailable: Bool {
        if case .available = availability {
            return true
        } else {
            return false
        }
    }

    /// Rejects a sound that the model does not list in ``capabilities``.
    func validateSound(_ sound: SoundIsolator.Sound) throws {
        guard capabilities.sounds.contains(sound) else {
            throw SoundIsolationError.unsupportedSound(
                "The model cannot isolate the sound \"\(sound.rawValue)\"."
            )
        }
    }
}

/// The sounds, native audio format rules, and automatic conversions that a sound isolation model supports.
///
/// The isolator checks ``sounds`` before preparing assets, opening files, converting buffers,
/// or reading from a stream, and validates each ``SoundIsolationRequest`` with
/// ``SoundIsolationRequest/validate(for:)`` before creating executors or staging files.
public struct SoundIsolationCapabilities: Sendable, Hashable {
    /// How a model's engine accepts sample rates before resampling.
    public struct SampleRateSupport: Sendable, Hashable {
        enum Storage: Sendable, Hashable {
            case any
            case fixed(Double)
            case range(ClosedRange<Double>)
            case set(Set<Double>)
            case runtimeDetermined
        }

        let storage: Storage

        private init(_ storage: Storage) {
            self.storage = storage
        }

        /// The engine accepts any valid PCM sample rate natively, up to the package limit.
        public static let any = SampleRateSupport(.any)

        /// The engine runs at one native sample rate, in hertz.
        ///
        /// `sampleRate` must be finite, positive, and no greater than the package's maximum sample rate.
        public static func fixed(_ sampleRate: Double) -> SampleRateSupport {
            precondition(
                sampleRate.isFinite && sampleRate > 0 && sampleRate <= PCM.maximumSampleRate,
                "A native sample rate must be finite, positive, and at most \(PCM.maximumSampleRate) Hz."
            )
            return SampleRateSupport(.fixed(sampleRate))
        }

        /// The engine accepts native sample rates in a closed range, in hertz.
        ///
        /// Both bounds must be finite, positive, and no greater than the package's maximum sample rate.
        public static func range(_ rates: ClosedRange<Double>) -> SampleRateSupport {
            precondition(
                rates.lowerBound.isFinite && rates.upperBound.isFinite
                    && rates.lowerBound > 0 && rates.upperBound <= PCM.maximumSampleRate,
                "Native sample rate bounds must be finite, positive, and at most \(PCM.maximumSampleRate) Hz."
            )
            return SampleRateSupport(.range(rates))
        }

        /// The engine accepts a non-empty set of native sample rates, in hertz.
        ///
        /// Every rate must be finite, positive, and no greater than the package's maximum sample rate.
        public static func set(_ rates: Set<Double>) -> SampleRateSupport {
            precondition(
                !rates.isEmpty
                    && rates.allSatisfy { $0.isFinite && $0 > 0 && $0 <= PCM.maximumSampleRate },
                "A native sample rate set must be non-empty and contain only finite positive rates up to \(PCM.maximumSampleRate) Hz."
            )
            return SampleRateSupport(.set(rates))
        }

        /// The engine accepts sample rates determined at run time, such as by probing an audio unit.
        public static let runtimeDetermined = SampleRateSupport(.runtimeDetermined)

        /// The fixed native sample rate, when the engine runs at a single rate.
        public var fixedSampleRate: Double? {
            if case .fixed(let rate) = storage { return rate }
            return nil
        }

        /// Whether sample-rate support is determined at run time rather than declared ahead of time.
        public var requiresRuntimeProbe: Bool {
            if case .runtimeDetermined = storage { return true }
            return false
        }

        /// Returns whether the engine accepts `sampleRate` natively without resampling,
        /// or `nil` when support is determined at run time.
        ///
        /// Rates that are not finite, not positive, or above the package limit always return `false`.
        public func supportsNatively(_ sampleRate: Double) -> Bool? {
            guard sampleRate.isFinite, sampleRate > 0, sampleRate <= PCM.maximumSampleRate else {
                return false
            }
            switch storage {
            case .any: return true
            case .fixed(let rate): return sampleRate == rate
            case .range(let rates): return rates.contains(sampleRate)
            case .set(let rates): return rates.contains(sampleRate)
            case .runtimeDetermined: return nil
            }
        }
    }

    /// How a model's engine accepts channel counts natively.
    public struct ChannelSupport: Sendable, Hashable {
        enum Storage: Sendable, Hashable {
            case any
            case exact(Int)
            case range(ClosedRange<Int>)
            case runtimeDetermined
        }

        let storage: Storage

        private init(_ storage: Storage) {
            self.storage = storage
        }

        /// The engine accepts any valid channel count natively, up to the package limit.
        public static let any = ChannelSupport(.any)

        /// The engine accepts one native channel count, such as `1` for mono.
        ///
        /// `count` must be between `1` and the package's maximum channel count.
        public static func exact(_ count: Int) -> ChannelSupport {
            precondition(
                (1 ... PCM.maximumChannelCount).contains(count),
                "A native channel count must be between 1 and \(PCM.maximumChannelCount)."
            )
            return ChannelSupport(.exact(count))
        }

        /// The engine accepts a closed range of native channel counts, such as `1 ... 2` for mono and stereo.
        ///
        /// Both bounds must be between `1` and the package's maximum channel count.
        public static func range(_ counts: ClosedRange<Int>) -> ChannelSupport {
            precondition(
                counts.lowerBound >= 1 && counts.upperBound <= PCM.maximumChannelCount,
                "Native channel bounds must be between 1 and \(PCM.maximumChannelCount)."
            )
            return ChannelSupport(.range(counts))
        }

        /// The engine accepts channel counts determined at run time.
        public static let runtimeDetermined = ChannelSupport(.runtimeDetermined)

        /// Whether channel support is determined at run time rather than declared ahead of time.
        public var requiresRuntimeProbe: Bool {
            if case .runtimeDetermined = storage { return true }
            return false
        }

        /// Returns whether the engine accepts `channelCount` natively without downmix or per-channel splitting,
        /// or `nil` when support is determined at run time.
        ///
        /// Counts outside `1 ... 65_535` always return `false`.
        public func supportsNatively(_ channelCount: Int) -> Bool? {
            guard (1 ... PCM.maximumChannelCount).contains(channelCount) else { return false }
            switch storage {
            case .any: return true
            case .exact(let count): return channelCount == count
            case .range(let range): return range.contains(channelCount)
            case .runtimeDetermined: return nil
            }
        }
    }

    /// The sounds that the model can isolate.
    public var sounds: Set<SoundIsolator.Sound>

    /// The sample rates that the model's engine processes natively.
    public var nativeSampleRates: SampleRateSupport

    /// The channel counts that the model's engine processes natively.
    public var nativeChannels: ChannelSupport

    /// Whether the isolator automatically resamples other sample rates to and from the engine's native rate.
    public var resamplesOtherSampleRates: Bool

    /// Whether ``IsolationOptions/channelPolicy`` applies when the input has more channels than the engine takes natively.
    public var supportsChannelPolicy: Bool

    /// Creates capabilities.
    ///
    /// - Parameters:
    ///   - sounds: The sounds that the model can isolate.
    ///   - nativeSampleRates: The sample rates that the engine processes natively.
    ///   - nativeChannels: The channel counts that the engine processes natively.
    ///   - resamplesOtherSampleRates: Whether the isolator resamples other sample rates for this model.
    ///   - supportsChannelPolicy: Whether ``IsolationOptions/channelPolicy`` applies to extra channels.
    public init(
        sounds: Set<SoundIsolator.Sound> = [.voice],
        nativeSampleRates: SampleRateSupport = .runtimeDetermined,
        nativeChannels: ChannelSupport = .runtimeDetermined,
        resamplesOtherSampleRates: Bool = true,
        supportsChannelPolicy: Bool = true
    ) {
        self.sounds = sounds
        self.nativeSampleRates = nativeSampleRates
        self.nativeChannels = nativeChannels
        self.resamplesOtherSampleRates = resamplesOtherSampleRates
        self.supportsChannelPolicy = supportsChannelPolicy
    }
}

/// The sound to isolate and the format of the audio that a stream supplies.
public struct SoundIsolationRequest: Sendable, Equatable {
    /// The sound to isolate.
    public var sound: SoundIsolator.Sound

    /// The sample rate of the input, in hertz.
    public var sampleRate: Double

    /// The number of channels in the input.
    public var channelCount: Int

    /// Creates a request.
    ///
    /// - Parameters:
    ///   - sound: The sound to isolate.
    ///   - sampleRate: The sample rate of the input, in hertz.
    ///   - channelCount: The number of channels in the input.
    public init(sound: SoundIsolator.Sound, sampleRate: Double, channelCount: Int) {
        self.sound = sound
        self.sampleRate = sampleRate
        self.channelCount = channelCount
    }

    /// Checks whether a model with `capabilities` can serve this request.
    ///
    /// - Parameter capabilities: The selected model's capabilities.
    /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/unsupportedSound`` when
    ///   `capabilities` does not include ``sound``, ``SoundIsolationError/Kind/invalidAudio`` when
    ///   ``sampleRate`` or ``channelCount`` is malformed, or ``SoundIsolationError/Kind/unsupportedAudioFormat``
    ///   when the input format exceeds package limits or cannot be served or adapted under `capabilities`.
    public func validate(for capabilities: SoundIsolationCapabilities) throws {
        guard capabilities.sounds.contains(sound) else {
            throw SoundIsolationError.unsupportedSound(
                "The model cannot isolate the sound \"\(sound.rawValue)\"."
            )
        }
        try PCM.validateFormat(sampleRate: sampleRate, channelCount: channelCount)

        if capabilities.nativeChannels.supportsNatively(channelCount) == false {
            let canAdaptWithChannelPolicy =
                channelCount > 1
                && capabilities.supportsChannelPolicy
                && capabilities.nativeChannels.supportsNatively(1) != false
            guard canAdaptWithChannelPolicy else {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "The model does not support \(channelCount)-channel input."
                )
            }
        }

        if capabilities.nativeSampleRates.supportsNatively(sampleRate) == false {
            guard capabilities.resamplesOtherSampleRates else {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "The model does not support \(sampleRate) Hz input without resampling."
                )
            }
            if let fixedRate = capabilities.nativeSampleRates.fixedSampleRate {
                let preflightChannels =
                    capabilities.nativeChannels.supportsNatively(channelCount) == true ? channelCount : 1
                _ = try StreamResampler(from: sampleRate, to: fixedRate, channelCount: preflightChannels)
                _ = try StreamResampler(from: fixedRate, to: sampleRate, channelCount: preflightChannels)
            }
        }
    }
}

/// A type that isolates the sound in one stream of audio.
///
/// The isolator calls ``process(_:)`` with consecutive pieces of the input,
/// then ``finish()`` once.
/// The isolator's calls never overlap: it waits for one call to return before it makes the next.
/// An executor that you write does not need to support overlapping calls.
///
/// If you call an executor yourself, follow the same rule,
/// because the result of overlapping calls on an executor is not defined in general.
/// The executors of this package's models are safe to call from more than one task:
/// they run overlapping calls one at a time.
/// They do not define which of two competing calls runs first,
/// so give the pieces of a stream from one task, in order.
///
/// An executor does not align or trim its output.
/// It states its ``latency``, and the isolator removes that many frames from the start
/// of the output and makes the output as long as the input.
/// An executor can return any number of frames from each call, including none,
/// so an engine that works in windows, or a service that answers once,
/// returns audio when it has some.
///
/// The executor works at its own ``sampleRate`` and ``channelCount``.
/// Every ``AudioSamples`` value that it receives and returns has that channel count.
public protocol SoundIsolationExecutor: Sendable {
    /// The sample rate of the audio that the executor reads and writes, in hertz.
    var sampleRate: Double { get }

    /// The number of channels that the executor reads and writes.
    var channelCount: Int { get }

    /// The number of frames by which the output trails the input.
    ///
    /// Frame `n` of the input corresponds to frame `n + latency` of all the audio
    /// that the executor returns.
    var latency: Int { get }

    /// Takes the next frames of the input and returns the output that is ready.
    ///
    /// - Parameter input: The next frames of the input.
    /// - Returns: Isolated audio, which can have any number of frames.
    /// - Throws: A ``SoundIsolationError`` when the input or the engine fails,
    ///   or `CancellationError` when the task is cancelled.
    ///   The isolator wraps any other error in ``SoundIsolationError/backendFailure(underlying:)``.
    ///   After an error, the isolator makes no more calls to the executor.
    func process(_ input: AudioSamples) async throws -> AudioSamples

    /// Returns the output that remains after the last input.
    ///
    /// The isolator pads or trims the end of the output to the input's length,
    /// so the executor can return less than its latency here.
    ///
    /// - Returns: The rest of the isolated audio.
    /// - Throws: A ``SoundIsolationError`` when the engine fails,
    ///   or `CancellationError` when the task is cancelled.
    ///   The isolator wraps any other error in ``SoundIsolationError/backendFailure(underlying:)``.
    func finish() async throws -> AudioSamples
}
