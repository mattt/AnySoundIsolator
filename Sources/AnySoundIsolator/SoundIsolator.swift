import AVFoundation
import Foundation

/// Isolates a sound, such as a voice, from a recording or a live stream.
///
/// Create an isolator with a model, which is the engine that does the work,
/// then give it a file, a buffer, or a sequence of buffers:
///
/// ```swift
/// let isolator = SoundIsolator()
/// try await isolator.isolate(contentsOf: recording, to: voice)
/// ```
///
/// Every model gives output with the same properties:
///
/// - The isolated sound has the input's sample rate, channel count, and number of frames.
/// - Frame `n` of the output corresponds to frame `n` of the input.
///   The isolator removes an engine's delay, so you never correct for it.
///
/// When the input has more channels than the engine takes,
/// ``IsolationOptions/channelPolicy`` selects what the isolator does.
/// By default it isolates the sound in the average of the channels
/// and puts that one result in every channel of the output.
///
/// Because of this, the sound that the isolator removed is the input minus the output.
/// ``IsolatedAudio`` provides the removed background and a mix of the two.
///
/// An isolator is a value with no state.
/// You can use one isolator for many files and streams at the same time;
/// each has its own executor.
public struct SoundIsolator: Sendable {
    /// A kind of sound that a model can isolate.
    ///
    /// Voice is the only sound now.
    /// The type can gain values, such as music, without a change to the rest of the API.
    public struct Sound: RawRepresentable, Hashable, Sendable {
        /// The name of the sound, such as `voice`.
        public let rawValue: String

        /// Creates a sound from its name.
        ///
        /// - Parameter rawValue: The name of the sound.
        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// A person's voice, apart from noise, music, and other background sound.
        public static let voice = Sound(rawValue: "voice")
    }

    /// The engine that isolates the sound.
    private let model: any SoundIsolationModel

    /// The sound that the isolator keeps.
    public let sound: Sound

    /// Creates an isolator.
    ///
    /// Creating an isolator does not load a model or check that it supports the sound.
    /// An unsupported sound is an error when isolation starts.
    ///
    /// - Parameters:
    ///   - model: The engine to use. The default is the system's audio unit, which needs no download.
    ///   - sound: The sound to keep.
    public init(model: any SoundIsolationModel = SystemSoundIsolationModel(), isolating sound: Sound = .voice) {
        self.model = model
        self.sound = sound
    }

    /// The lowercase path extensions of the audio file types that ``isolate(contentsOf:to:background:options:progress:)`` can write.
    public static let writableFileExtensions: Set<String> = ["wav", "caf", "m4a"]

    /// The capabilities of the isolator's model.
    public var capabilities: SoundIsolationCapabilities { model.capabilities }

    /// Whether the model is ready to isolate sound.
    public var isAvailable: Bool { model.isAvailable }

    /// Returns a request that installs the model's assets,
    /// or `nil` when the model needs none or they are installed.
    ///
    /// Isolation never downloads.
    /// For a model with assets, call this method first and install what it asks for:
    ///
    /// ```swift
    /// if let request = try await isolator.assetInstallationRequest() {
    ///     try await request.downloadAndInstall()
    /// }
    /// ```
    ///
    /// - Throws: A ``SoundIsolationError`` when the model does not support ``sound``
    ///   or cannot run on this device.
    public func assetInstallationRequest() async throws -> AssetInstallationRequest? {
        try model.validateSound(sound)
        do {
            return try await model.assetInstallationRequest()
        } catch {
            throw isolationError(error)
        }
    }

    // MARK: - Files

    /// Isolates the sound in an audio file and writes it to another file.
    ///
    /// The isolator reads and writes one block at a time.
    /// With a model that returns its output as the input arrives, as the models of this package do,
    /// the length of the file does not change the memory that the isolator uses.
    /// The isolator keeps the input frames that have no output yet,
    /// so an engine that returns everything at the end needs memory for the whole file.
    /// The source can be any file that `AVAudioFile` reads.
    /// The destination's path extension selects its type:
    /// `wav` and `caf` hold Float32 samples and so hold the output exactly
    /// (`wav` requires whole-hertz sample rates; `caf` also preserves fractional rates);
    /// `m4a` holds AAC, which is smaller and is not exact.
    /// The source, the destination, and the background must be different files,
    /// and a destination cannot be a directory.
    /// A destination that is a symbolic link must have the same extension, ignoring case, as the file it names.
    /// The isolator checks both destinations and known encoder format restrictions before staging files;
    /// any encoder error discovered while creating or writing a staged file still discards temporary files
    /// and preserves existing destinations.
    ///
    /// The isolator writes each output to a temporary file in the destination's directory.
    /// When all the audio is written, it closes each temporary file, checks that the file opens and is complete,
    /// checks for cancellation one final time,
    /// and then moves each temporary file to its destination, replacing any existing file there.
    /// Once replacement starts after that final check, it runs to completion.
    /// If isolation fails or is cancelled before that,
    /// the isolator removes the temporary files and leaves each destination as it was:
    /// an existing file keeps its content, and no new file appears.
    ///
    /// The two moves are separate steps.
    /// The isolator moves the background first and the isolated sound second.
    /// If the second move fails, the method throws,
    /// `destination` is as it was, and `background` holds its new content.
    ///
    /// - Parameters:
    ///   - source: The location of the recording.
    ///   - destination: The location for the isolated sound.
    ///   - background: The location for the sound that was removed, or `nil` to not write it.
    ///     At each frame, the two files add up to the source.
    ///   - options: Options for this file, such as the channel policy.
    ///   - progress: A progress object to update.
    ///     The isolator sets its total to the number of frames in the source.
    /// - Throws: A ``SoundIsolationError``, or `CancellationError`.
    public func isolate(
        contentsOf source: URL,
        to destination: URL,
        background: URL? = nil,
        options: IsolationOptions = IsolationOptions(),
        progress: Progress? = nil
    ) async throws {
        try await isolate(
            contentsOf: source,
            to: destination,
            background: background,
            options: options,
            progress: progress,
            afterHeaderValidation: nil,
            afterClose: nil
        )
    }

    /// The entry point with hooks for tests, which the `silence` command also uses in debug builds.
    ///
    /// Each hook runs in the caller's task, so it can read the task's cancellation.
    ///
    /// - Parameters:
    ///   - afterHeaderValidation: Runs after the source's header is checked and before any file is created.
    ///   - afterStaging: Runs after every temporary file is created and before any audio is read.
    ///   - afterWrite: Runs after each piece of audio is written to the temporary files.
    ///   - afterClose: Runs after the temporary files are closed and before they are checked.
    package func isolate(
        contentsOf source: URL,
        to destination: URL,
        background: URL? = nil,
        options: IsolationOptions = IsolationOptions(),
        progress: Progress? = nil,
        afterHeaderValidation: (@Sendable () -> Void)? = nil,
        afterStaging: (@Sendable () -> Void)? = nil,
        afterWrite: (@Sendable () -> Void)? = nil,
        afterClose: (@Sendable () -> Void)? = nil
    ) async throws {
        try Task.checkCancellation()
        // Capture capabilities once for this file isolation call and check the sound before opening any file.
        let capabilities = model.capabilities
        guard capabilities.sounds.contains(sound) else {
            throw SoundIsolationError.unsupportedSound("The model does not isolate \(sound.rawValue).")
        }
        // Check every location before any file is opened or created.
        let isolatedLocation = try AudioFile.destination(destination)
        let backgroundLocation = try background.map { try AudioFile.destination($0) }
        let locations =
            [source.resolvingSymlinksInPath().standardizedFileURL, isolatedLocation]
            + (backgroundLocation.map { [$0] } ?? [])
        for (index, location) in locations.enumerated() {
            guard !locations[..<index].contains(where: { AudioFile.isSameFile($0, location) }) else {
                throw SoundIsolationError.unsupportedOutput(
                    "The source, the destination, and the background must be different files."
                )
            }
        }
        let reader = AudioFileReader(url: source, blockSize: 32_768)
        let header = try await reader.openHeader()
        let frameCount = header.length
        let format = header.format
        // Validate the actual source header against the model's capabilities and output encoders before staging.
        do {
            try SoundIsolationRequest(
                sound: sound,
                sampleRate: format.sampleRate,
                channelCount: Int(format.channelCount)
            ).validate(for: capabilities)
            try AudioFile.validateOutputFormat(format, for: isolatedLocation)
            if let backgroundLocation {
                try AudioFile.validateOutputFormat(format, for: backgroundLocation)
            }
        } catch {
            await reader.close()
            throw error
        }
        afterHeaderValidation?()
        progress?.totalUnitCount = frameCount
        progress?.completedUnitCount = 0

        var staged: [StagedAudioFile] = []
        do {
            let isolatedFile = try StagedAudioFile(destination: isolatedLocation, format: format)
            staged.append(isolatedFile)
            let backgroundFile = try backgroundLocation.map { try StagedAudioFile(destination: $0, format: format) }
            if let backgroundFile { staged.append(backgroundFile) }
            afterStaging?()
            // Read blocks from the same open file whose header was validated above.
            let fileBuffers = AudioFileBuffers(reader: reader, url: source)
            let stream = IsolationStream(
                source: fileBuffers,
                model: model,
                sound: sound,
                options: options,
                capabilitiesSnapshot: capabilities
            )
            var writtenFrameCount: AVAudioFramePosition = 0
            for try await audio in stream {
                try isolatedFile.write(audio.isolatedStorage)
                try backgroundFile?.write(audio.background())
                writtenFrameCount += AVAudioFramePosition(audio.isolatedStorage.frameLength)
                progress?.completedUnitCount = writtenFrameCount
                afterWrite?()
            }
            try Task.checkCancellation()
            // Close each file before its move, so that its header is written.
            for file in staged { file.close() }
            afterClose?()
            // The close reports no error, so check each file before it replaces anything.
            for file in staged { try file.verify(frameCount: writtenFrameCount) }
            // Final cancellation check immediately before replacing destinations.
            try Task.checkCancellation()
            // The background moves first, so a failure of either move leaves the destination as it was.
            for file in staged.reversed() { try file.replaceDestination() }
        } catch {
            await reader.close()
            for file in staged { file.discard() }
            throw error
        }
    }

    /// Isolates the sound in a file and returns it in pieces while the file is processed.
    ///
    /// Use this method to play, show, or save the start of a long recording
    /// before the isolator reaches its end.
    ///
    /// - Parameters:
    ///   - source: The location of a file that `AVAudioFile` reads.
    ///   - options: Options for this file, such as the channel policy.
    /// - Returns: A sendable asynchronous sequence that reads the file when you iterate it.
    public func streamIsolation(
        contentsOf source: URL,
        options: IsolationOptions = IsolationOptions()
    ) -> some AsyncSequence<IsolatedAudio, any Error> & Sendable {
        let buffers = AudioFileBuffers(url: source, validatesHeaderWithCapabilities: true)
        return streamIsolation(of: buffers, options: options)
    }

    // MARK: - Buffers

    /// Isolates the sound in a sequence of audio, such as live audio.
    ///
    /// The audio can be in any PCM format.
    /// Every input must have the same format, and each follows the one before it without a gap.
    /// Wrap each capture buffer in an ``AudioInput``, which copies it:
    ///
    /// ```swift
    /// let (buffers, input) = AsyncStream<AudioInput>.makeStream()
    /// // In the capture callback: input.yield(AudioInput(buffer: buffer))
    ///
    /// for try await audio in isolator.streamIsolation(of: buffers) {
    ///     player.scheduleBuffer(audio.buffer, completionHandler: nil)
    /// }
    /// ```
    ///
    /// Do not wait for the player with `await player.scheduleBuffer(audio.buffer)`.
    /// That call returns after the player has consumed the buffer, which leaves a gap before the next one.
    ///
    /// - Parameters:
    ///   - audio: The input, in order.
    ///   - options: Options for this stream, such as the channel policy.
    /// - Returns: A stream that reads the input when you iterate it.
    public func streamIsolation<Source: AsyncSequence>(
        of audio: Source,
        options: IsolationOptions = IsolationOptions()
    ) -> IsolationStream<Source> where Source.Element == AudioInput {
        IsolationStream(source: audio, model: model, sound: sound, options: options)
    }

    /// Isolates the sound in one buffer.
    ///
    /// Use this method for audio that is already in memory.
    /// The method runs on the caller's actor until it first suspends,
    /// and it reads the buffer before then, so the buffer does not cross to another actor.
    /// For live audio, use ``streamIsolation(of:options:)``:
    /// separate calls to this method do not share an engine's state,
    /// so the output would be wrong at each boundary between buffers.
    ///
    /// - Parameters:
    ///   - buffer: Audio in any PCM format.
    ///   - options: Options for this buffer, such as the channel policy.
    /// - Returns: The isolated sound and the source, both as long as the buffer.
    /// - Throws: A ``SoundIsolationError``, or `CancellationError`.
    nonisolated(nonsending) public func isolate(
        _ buffer: AVAudioPCMBuffer,
        options: IsolationOptions = IsolationOptions()
    ) async throws -> IsolatedAudio {
        try Task.checkCancellation()
        let capabilities = model.capabilities
        guard capabilities.sounds.contains(sound) else {
            throw SoundIsolationError.unsupportedSound("The model does not isolate \(sound.rawValue).")
        }
        // Validate the buffer format against model capabilities before converting samples.
        try SoundIsolationRequest(
            sound: sound,
            sampleRate: buffer.format.sampleRate,
            channelCount: Int(buffer.format.channelCount)
        ).validate(for: capabilities)
        var intake = Intake()
        let samples = try intake.samples(from: buffer)
        let sampleRate = buffer.format.sampleRate
        let format = try PCM.floatFormat(matching: buffer.format)

        let pipeline = IsolationPipeline(model: model, sound: sound, options: options, capabilities: capabilities)
        var pieces = try await pipeline.process(samples, sampleRate: sampleRate)
        try Task.checkCancellation()
        pieces += try await pipeline.finish()

        var result = IsolatedSamples(
            isolated: AudioSamples(uncheckedChannelCount: samples.channelCount),
            source: AudioSamples(uncheckedChannelCount: samples.channelCount),
            position: 0
        )
        for piece in pieces {
            result.isolated.append(piece.isolated)
            result.source.append(piece.source)
        }
        // The engine can return from `finish()` after the task was cancelled.
        try Task.checkCancellation()
        return try IsolatedAudio(result, format: format)
    }
}
