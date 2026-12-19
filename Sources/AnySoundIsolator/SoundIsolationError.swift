import Foundation

/// An error in configuration, audio, assets, or a sound isolation engine.
///
/// Every error has a ``kind`` that names what went wrong
/// and a ``context`` that carries its ``Context/debugDescription`` and any ``Context/underlyingError``.
/// Cancellation is reported as `CancellationError`, not as a `SoundIsolationError`.
/// An error that the input sequence of a stream throws is rethrown unchanged.
///
/// Match an error by its kind:
///
/// ```swift
/// do {
///     try await isolator.isolate(contentsOf: recording, to: voice)
/// } catch let error as SoundIsolationError where error.kind == .assetsUnavailable {
///     print("Install assets first: \(error.message)")
/// }
/// ```
public struct SoundIsolationError: Error, Sendable, CustomStringConvertible, LocalizedError {
    /// Details about a sound isolation failure.
    public struct Context: Sendable {
        /// A description of the error for a person or a log.
        public let debugDescription: String

        /// The error that caused this one, such as a system framework's or engine's error.
        public let underlyingError: (any Error)?

        /// Creates an error context.
        ///
        /// - Parameters:
        ///   - debugDescription: A description of what went wrong.
        ///   - underlyingError: The error that caused this one, if any.
        public init(debugDescription: String, underlyingError: (any Error)? = nil) {
            self.debugDescription = debugDescription
            self.underlyingError = underlyingError
        }
    }

    /// What went wrong.
    ///
    /// More kinds can be added in future minor releases, so a `switch` over kinds requires a `default` case.
    public struct Kind: Hashable, Sendable, CustomStringConvertible {
        /// The name of the kind, such as "Assets unavailable".
        public let description: String

        private init(_ description: String) {
            self.description = description
        }

        /// The model does not isolate the requested sound.
        public static let unsupportedSound = Kind("Unsupported sound")

        /// The model, converter, or output encoder does not support the requested audio format.
        public static let unsupportedAudioFormat = Kind("Unsupported audio format")

        /// The requested output file type, destination path, or symbolic link is not supported.
        public static let unsupportedOutput = Kind("Unsupported output")

        /// The model checkpoint file is missing metadata, has an unsupported architecture, or has invalid weights.
        public static let unsupportedCheckpoint = Kind("Unsupported checkpoint")

        /// A configuration option or parameter value is outside its supported range.
        public static let unsupportedConfiguration = Kind("Unsupported configuration")

        /// The model cannot run on this device.
        public static let unavailableModel = Kind("Unavailable model")

        /// The model's assets are absent or still installing; install them before isolating sound.
        public static let assetsUnavailable = Kind("Assets unavailable")

        /// An asset file failed verification.
        ///
        /// Either the file does not match its expected size or digest,
        /// or the check could not finish: the file is absent, is not a regular file,
        /// or changed while it was read. The message says which.
        /// A file whose check could not finish is left as it is.
        public static let assetVerificationFailed = Kind("Asset verification failed")

        /// The audio cannot be read, contains nonfinite samples, or changed format during a stream.
        public static let invalidAudio = Kind("Invalid audio")

        /// An engine returned audio that does not match its own description.
        public static let invalidResult = Kind("Invalid result")

        /// An operation was called in an invalid state, such as after an executor finished.
        public static let invalidState = Kind("Invalid state")

        /// An engine or a system framework failed; ``SoundIsolationError/underlyingError`` holds the cause.
        public static let backendFailure = Kind("Backend failure")
    }

    /// What went wrong.
    public let kind: Kind

    /// Details about the error, including its description and any underlying error.
    public let context: Context

    /// A description of the error.
    public var message: String { context.debugDescription }

    /// The error that caused this one, if any.
    public var underlyingError: (any Error)? { context.underlyingError }

    /// Creates a sound isolation error with a kind and context.
    ///
    /// - Parameters:
    ///   - kind: What went wrong.
    ///   - context: Details about the error.
    public init(kind: Kind, context: Context) {
        self.kind = kind
        self.context = context
    }

    /// Creates a sound isolation error.
    ///
    /// Prefer the static factories, such as ``assetsUnavailable(_:)``,
    /// for the errors that they cover.
    ///
    /// - Parameters:
    ///   - kind: What went wrong.
    ///   - message: A description of the error.
    ///     If `nil`, the description is built from the kind and the underlying error.
    ///   - underlyingError: The error that caused this one.
    public init(kind: Kind, message: String? = nil, underlyingError: (any Error)? = nil) {
        self.kind = kind
        let description =
            message
            ?? underlyingError.map { "\(kind): \($0.localizedDescription)" }
            ?? kind.description
        self.context = Context(debugDescription: description, underlyingError: underlyingError)
    }

    /// The message of the error.
    public var description: String { message }

    /// A description of the error for a person to read.
    public var errorDescription: String? { message }
}

extension SoundIsolationError {
    /// The model does not isolate the requested sound.
    public static func unsupportedSound(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unsupportedSound, message: message)
    }

    /// The model, converter, or output encoder does not support the requested audio format.
    public static func unsupportedAudioFormat(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unsupportedAudioFormat, message: message)
    }

    /// The requested output file type, destination path, or symbolic link is not supported.
    public static func unsupportedOutput(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unsupportedOutput, message: message)
    }

    /// The model checkpoint file is not supported.
    public static func unsupportedCheckpoint(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unsupportedCheckpoint, message: message)
    }

    /// A configuration option or parameter value is not supported.
    public static func unsupportedConfiguration(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unsupportedConfiguration, message: message)
    }

    /// The model cannot run on this device.
    public static func unavailableModel(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .unavailableModel, message: message)
    }

    /// The model's assets are absent or still installing; install them before isolating sound.
    public static func assetsUnavailable(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .assetsUnavailable, message: message)
    }

    /// An asset file does not match its expected size or digest,
    /// or its check could not finish: the file is absent, is not a regular file, or changed while it was read.
    public static func assetVerificationFailed(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .assetVerificationFailed, message: message)
    }

    /// The audio cannot be read, contains nonfinite samples, or changed format during a stream.
    public static func invalidAudio(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .invalidAudio, message: message)
    }

    /// An engine returned audio that does not match its own description.
    public static func invalidResult(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .invalidResult, message: message)
    }

    /// An operation was called in an invalid state.
    public static func invalidState(_ message: String) -> SoundIsolationError {
        SoundIsolationError(kind: .invalidState, message: message)
    }

    /// An engine or a system framework failed; the original error is kept.
    public static func backendFailure(underlying: any Error) -> SoundIsolationError {
        SoundIsolationError(
            kind: .backendFailure,
            message: "Sound isolation failed: \(underlying.localizedDescription)",
            underlyingError: underlying
        )
    }
}

/// Wraps an engine's error, and keeps cancellation and package errors as they are.
func isolationError(_ error: any Error) -> any Error {
    if error is CancellationError || error is SoundIsolationError { return error }
    return SoundIsolationError.backendFailure(underlying: error)
}
