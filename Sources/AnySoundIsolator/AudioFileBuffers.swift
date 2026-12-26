import AVFoundation
import AudioToolbox

/// The metadata read from an open audio file's header.
struct AudioFileHeader: @unchecked Sendable {
    let length: AVAudioFramePosition
    let format: AVAudioFormat
}

/// The audio of a file as a sequence of inputs for a stream.
///
/// The sequence opens the file when iteration starts and reads it one block at a time,
/// so a long recording is never in memory all at once.
/// Each input is deinterleaved Float32 audio at the file's sample rate and channel count.
/// The sequence reads the types that `AVAudioFile` reads.
struct AudioFileBuffers: AsyncSequence, Sendable {
    /// A block of the file's audio.
    typealias Element = AudioInput

    /// An error from reading the file, or `CancellationError`.
    typealias Failure = any Error

    /// The location of the file.
    let url: URL

    /// The largest number of frames in one input.
    let blockSize: AVAudioFrameCount

    /// Optional pre-opened reader, used by `isolate(contentsOf:)` so header checks and block reads share one open file.
    private let sharedReader: AudioFileReader?

    /// Optional validation run on the file's format as soon as the header is opened, even for empty files.
    private let validateFormat: (@Sendable (Double, Int) throws -> Void)?

    /// Whether iteration validates the opened file header against the capability snapshot captured by ``IsolationStream``.
    private let validatesHeaderWithCapabilities: Bool

    /// Creates a sequence of a file's audio.
    ///
    /// - Parameters:
    ///   - url: The location of an audio file.
    ///   - blockSize: The largest number of frames in one input.
    ///   - validatesHeaderWithCapabilities: Whether ``IsolationStream`` injects its per-iteration capability snapshot
    ///     for file-header validation.
    ///   - validateFormat: Optional format validation run on the open file's header before reading blocks.
    init(
        url: URL,
        blockSize: AVAudioFrameCount = 32_768,
        validatesHeaderWithCapabilities: Bool = false,
        validateFormat: (@Sendable (Double, Int) throws -> Void)? = nil
    ) {
        precondition(blockSize > 0, "The block size must be positive.")
        self.url = url
        self.blockSize = blockSize
        self.sharedReader = nil
        self.validatesHeaderWithCapabilities = validatesHeaderWithCapabilities
        self.validateFormat = validateFormat
    }

    /// Creates a sequence backed by an already-open reader.
    init(reader: AudioFileReader, url: URL, blockSize: AVAudioFrameCount = 32_768) {
        precondition(blockSize > 0, "The block size must be positive.")
        self.url = url
        self.blockSize = blockSize
        self.sharedReader = reader
        self.validatesHeaderWithCapabilities = false
        self.validateFormat = nil
    }

    /// Creates an iterator that opens the file and reads it from its start.
    func makeAsyncIterator() -> AsyncIterator {
        if let sharedReader {
            return AsyncIterator(url: url, blockSize: blockSize, reader: sharedReader)
        }
        return AsyncIterator(url: url, blockSize: blockSize, validateFormat: validateFormat)
    }

    /// Creates an iterator that validates the opened file header against one per-iteration capability snapshot.
    func makeAsyncIterator(
        sound: SoundIsolator.Sound,
        capabilities: SoundIsolationCapabilities
    ) -> AsyncIterator {
        if let sharedReader {
            return AsyncIterator(url: url, blockSize: blockSize, reader: sharedReader)
        }
        guard validatesHeaderWithCapabilities else {
            return AsyncIterator(url: url, blockSize: blockSize, validateFormat: validateFormat)
        }
        let customValidate = validateFormat
        return AsyncIterator(url: url, blockSize: blockSize) { sampleRate, channelCount in
            try SoundIsolationRequest(
                sound: sound,
                sampleRate: sampleRate,
                channelCount: channelCount
            ).validate(for: capabilities)
            try customValidate?(sampleRate, channelCount)
        }
    }

    /// Reads the file one block at a time.
    ///
    /// The iterator opens, reads, and decodes the file on a serial dispatch queue of its own,
    /// so a consumer on the main actor or another actor does not wait for the file there,
    /// and the work holds no thread of Swift's cooperative pool.
    /// Each call to ``next(isolation:)`` reads one block, and the iterator reads no block before a call.
    /// After the end of the file or an error, the iterator closes the file,
    /// and each later call to ``next(isolation:)`` returns `nil`.
    struct AsyncIterator: AsyncIteratorProtocol {
        let url: URL
        let blockSize: AVAudioFrameCount
        private let reader: AudioFileReader
        private var isFinished = false

        init(
            url: URL,
            blockSize: AVAudioFrameCount,
            queue: DispatchSerialQueue = DispatchSerialQueue(label: "AnySoundIsolator.AudioFileBuffers"),
            validateFormat: (@Sendable (Double, Int) throws -> Void)? = nil
        ) {
            self.url = url
            self.blockSize = blockSize
            self.reader = AudioFileReader(
                url: url,
                blockSize: blockSize,
                queue: queue,
                validateFormat: validateFormat
            )
        }

        init(url: URL, blockSize: AVAudioFrameCount, reader: AudioFileReader) {
            self.url = url
            self.blockSize = blockSize
            self.reader = reader
        }

        /// Reads the next block of the file.
        ///
        /// - Parameter actor: The actor that the caller runs on.
        /// - Returns: The next block, or `nil` at the end of the file and after an error.
        /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/invalidAudio``
        ///   when the file cannot be read or ends before the number of frames that it states, or `CancellationError`.
        mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws -> AudioInput? {
            // The reader has the end state too, which the copies of an iterator share.
            // This flag saves a finished iterator the wait for the reader's queue.
            guard !isFinished else { return nil }
            do {
                let input = try await reader.read()
                if input == nil { isFinished = true }
                return input
            } catch {
                isFinished = true
                throw error
            }
        }
    }
}

/// The open file of one iterator of ``AudioFileBuffers``.
///
/// `AVAudioFile` is not `Sendable`.
/// The actor owns the file, and only its methods touch it,
/// so one thread at a time uses the file, and the file never crosses to another actor.
/// What leaves the actor is an ``AudioInput``, which owns a copy of the block.
///
/// The actor's executor is a serial dispatch queue,
/// because the open, the read, and the decoding block their thread.
/// The methods run in the caller's task, so they see its cancellation.
///
/// The actor also holds the end state.
/// The copies of an iterator share one reader,
/// so a copy cannot open the file again after another copy reached the end or an error.
actor AudioFileReader {
    private let url: URL
    private let blockSize: AVAudioFrameCount
    private let queue: DispatchSerialQueue
    private let validateFormat: (@Sendable (Double, Int) throws -> Void)?
    private var file: AVAudioFile?
    private var hasValidatedHeader = false
    private var isFinished = false

    nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    init(
        url: URL,
        blockSize: AVAudioFrameCount,
        queue: DispatchSerialQueue = DispatchSerialQueue(label: "AnySoundIsolator.AudioFileBuffers"),
        validateFormat: (@Sendable (Double, Int) throws -> Void)? = nil
    ) {
        self.url = url
        self.blockSize = blockSize
        self.queue = queue
        self.validateFormat = validateFormat
    }

    deinit {
        file?.close()
    }

    /// Opens the file if not yet open and returns its header metadata.
    func openHeader() throws -> AudioFileHeader {
        try Task.checkCancellation()
        do {
            let file = try openIfNeeded()
            return AudioFileHeader(length: file.length, format: file.processingFormat)
        } catch {
            finish()
            throw error
        }
    }

    /// Explicitly closes the open file and marks the reader finished.
    func close() {
        finish()
    }

    /// Reads the next block, or returns `nil` at the end of the file.
    ///
    /// The first call opens the file.
    /// After the end of the file or an error, the reader closes the file, and each later call returns `nil`.
    func read() throws -> AudioInput? {
        guard !isFinished else { return nil }
        do {
            let input = try readBlock()
            if input == nil { finish() }
            return input
        } catch {
            finish()
            throw error
        }
    }

    private func openIfNeeded() throws -> AVAudioFile {
        if let file { return file }
        let opened = try AudioFile.open(url)
        self.file = opened
        if !hasValidatedHeader {
            hasValidatedHeader = true
            try validateFormat?(opened.processingFormat.sampleRate, Int(opened.processingFormat.channelCount))
        }
        return opened
    }

    private func readBlock() throws -> AudioInput? {
        try Task.checkCancellation()
        let file = try openIfNeeded()
        // One read can return fewer frames than the block size before the end of the file,
        // so the end is the file's length, not a short read.
        guard file.framePosition < file.length else { return nil }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: blockSize) else {
            throw SoundIsolationError.invalidAudio("An audio buffer could not be allocated.")
        }
        do {
            try file.read(into: buffer, frameCount: blockSize)
        } catch {
            throw SoundIsolationError.invalidAudio(
                "\(url.lastPathComponent) could not be read: \(error.localizedDescription)"
            )
        }
        // The file states more frames than this read reached.
        // To end the stream here would report a short output as a success.
        guard buffer.frameLength > 0 else {
            throw SoundIsolationError.invalidAudio(
                "\(url.lastPathComponent) ended after \(file.framePosition) of its \(file.length) frames."
            )
        }
        return AudioInput(owning: buffer)
    }

    /// Ends the reading and closes the file.
    private func finish() {
        isFinished = true
        file?.close()
        file = nil
    }
}

/// Opens audio files for reading and writing.
enum AudioFile {
    /// Opens a file for reading as deinterleaved Float32 audio.
    static func open(_ url: URL) throws -> AVAudioFile {
        do {
            return try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        } catch {
            throw SoundIsolationError.invalidAudio(
                "\(url.lastPathComponent) could not be opened as audio: \(error.localizedDescription)"
            )
        }
    }

    /// The path extensions of the file types that the isolator writes.
    static var writableExtensions: Set<String> { SoundIsolator.writableFileExtensions }

    /// Checks a destination before any file is opened,
    /// and returns the location that the output replaces.
    ///
    /// The location has its symbolic links resolved,
    /// so output through a link replaces or creates the file that the link names and keeps the link.
    /// The link and its resolved target must have the same extension, ignoring case,
    /// so the requested output format is preserved.
    static func destination(_ url: URL) throws -> URL {
        let requestedExtension = url.pathExtension.lowercased()
        guard url.isFileURL, writableExtensions.contains(requestedExtension) else {
            throw SoundIsolationError.unsupportedOutput(
                "\(url.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
        let location = try resolvingLinks(url)
        guard location.pathExtension.lowercased() == requestedExtension else {
            throw SoundIsolationError.unsupportedOutput(
                "\(url.lastPathComponent) is a link to \(location.lastPathComponent), which has another extension."
            )
        }
        var isDirectory: ObjCBool = false
        if FileManager.default.fileExists(atPath: location.path, isDirectory: &isDirectory), isDirectory.boolValue {
            throw SoundIsolationError.unsupportedOutput(
                "\(url.lastPathComponent) is a directory."
            )
        }
        return location
    }

    /// Resolves the symbolic links of a location, whether or not the file at the end exists.
    ///
    /// `resolvingSymlinksInPath()` leaves a path as it is when its last file does not exist,
    /// so this method uses it for the directory and follows the last component itself.
    /// The path is not standardized first, because that removes a `..` as text,
    /// and after a link to a directory the result can name another file.
    private static func resolvingLinks(_ url: URL) throws -> URL {
        var location = url
        // The system follows 32 links, and the last pass finds the file at the end.
        for _ in 0 ... MAXSYMLINKS {
            let directory = location.deletingLastPathComponent().resolvingSymlinksInPath()
            location = directory.appending(path: location.lastPathComponent)
            guard let target = try? FileManager.default.destinationOfSymbolicLink(atPath: location.path) else {
                return location
            }
            // A relative target starts at the directory that holds the link.
            location = target.hasPrefix("/") ? URL(filePath: target) : directory.appending(path: target)
        }
        throw SoundIsolationError.unsupportedOutput("\(url.lastPathComponent) is a link that leads to no file.")
    }

    /// Whether two locations name one file.
    ///
    /// Two different paths name one file when one is a hard link to the other,
    /// or when the file system ignores a difference between them, such as case.
    /// The second rule also applies when neither file exists yet:
    /// `Voice.wav` and `voice.wav` in one directory are one file on a volume that ignores case,
    /// so the second move would replace the first.
    static func isSameFile(_ first: URL, _ second: URL) -> Bool {
        if first == second || first.path == second.path { return true }
        if let firstIdentity = identity(of: first), let secondIdentity = identity(of: second) {
            return firstIdentity == secondIdentity
        }
        // A file is absent, so compare the directories and the names.
        let directory = first.deletingLastPathComponent()
        guard let directoryIdentity = identity(of: directory),
            directoryIdentity == identity(of: second.deletingLastPathComponent())
        else { return false }
        // Swift compares strings by canonical equivalence, as APFS and HFS+ compare names.
        // On a volume that compares the bytes of names, this refuses two names that would be two files.
        let (firstName, secondName) = (first.lastPathComponent, second.lastPathComponent)
        if firstName == secondName { return true }
        // When the volume does not say, the check assumes that it ignores case, as macOS volumes do by default.
        let isCaseSensitive =
            (try? directory.resourceValues(forKeys: [.volumeSupportsCaseSensitiveNamesKey]))?
            .volumeSupportsCaseSensitiveNames ?? false
        return !isCaseSensitive
            && firstName.folding(options: .caseInsensitive, locale: nil)
                == secondName.folding(options: .caseInsensitive, locale: nil)
    }

    /// The device and the inode of a file.
    private struct Identity: Equatable {
        let device: dev_t
        let inode: ino_t
    }

    /// The identity of a file, or `nil` when the file does not exist.
    private static func identity(of url: URL) -> Identity? {
        var status = stat()
        guard stat(url.path, &status) == 0 else { return nil }
        return Identity(device: status.st_dev, inode: status.st_ino)
    }

    /// Checks known encoder format restrictions for `destination` before staging any file.
    static func validateOutputFormat(_ format: AVAudioFormat, for destination: URL) throws {
        try PCM.validateFormat(sampleRate: format.sampleRate, channelCount: Int(format.channelCount))
        switch destination.pathExtension.lowercased() {
        case "wav":
            guard format.sampleRate == format.sampleRate.rounded(),
                UInt32(exactly: format.sampleRate) != nil
            else {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "WAV output requires a whole-hertz sample rate; got \(format.sampleRate) Hz. "
                        + "Use CAF to preserve fractional sample rates."
                )
            }
        case "caf":
            return
        case "m4a":
            guard supportsAACEncode(format: format) else {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "M4A (AAC) output does not support \(format.channelCount) channels at \(format.sampleRate) Hz."
                )
            }
        default:
            throw SoundIsolationError.unsupportedOutput(
                "\(destination.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
    }

    /// Checks whether CoreAudio's AAC encoder accepts `format` without changing its sample rate or channel count.
    private static func supportsAACEncode(format: AVAudioFormat) -> Bool {
        if let ranges = availableAACEncodeSampleRates() {
            let matchesRate = ranges.contains { range in
                format.sampleRate >= range.mMinimum && format.sampleRate <= range.mMaximum
            }
            guard matchesRate else { return false }
        }
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatMPEG4AAC,
            AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: Int(format.channelCount),
        ]
        guard let outputFormat = AVAudioFormat(settings: settings) else { return false }
        return AVAudioConverter(from: format, to: outputFormat) != nil
    }

    /// The sample-rate ranges that CoreAudio's AAC encoder supports, or `nil` if the query fails.
    private static func availableAACEncodeSampleRates() -> [AudioValueRange]? {
        var formatID = kAudioFormatMPEG4AAC
        let specifierSize = UInt32(MemoryLayout<AudioFormatID>.size)
        var propertySize: UInt32 = 0
        guard
            AudioFormatGetPropertyInfo(
                kAudioFormatProperty_AvailableEncodeSampleRates,
                specifierSize,
                &formatID,
                &propertySize
            ) == noErr,
            propertySize > 0
        else { return nil }
        let count = Int(propertySize) / MemoryLayout<AudioValueRange>.stride
        guard count > 0 else { return nil }
        var ranges = [AudioValueRange](repeating: AudioValueRange(), count: count)
        let status = AudioFormatGetProperty(
            kAudioFormatProperty_AvailableEncodeSampleRates,
            specifierSize,
            &formatID,
            &propertySize,
            &ranges
        )
        return status == noErr ? ranges : nil
    }

    /// The error domains whose numeric codes are CoreAudio / AudioToolbox `OSStatus` values.
    private static let audioStatusDomains: Set<String> = [
        NSOSStatusErrorDomain,
        AVFoundationErrorDomain,
        "com.apple.coreaudio.avfaudio",
    ]

    /// Whether an error from `AVAudioFile` or AudioToolbox represents an unsupported audio format
    /// rather than an I/O or permission failure.
    static func isFormatError(_ error: any Error) -> Bool {
        let nsError = error as NSError
        guard audioStatusDomains.contains(nsError.domain),
            let code = OSStatus(exactly: nsError.code)
        else { return false }
        return code == kAudioFormatUnsupportedDataFormatError
            || code == kAudioFileUnsupportedDataFormatError
            || code == kAudioConverterErr_FormatNotSupported
            || code == kAudioUnitErr_FormatNotSupported
            || code == kExtAudioFileError_InvalidDataFormat
            || code == kExtAudioFileError_MaxPacketSizeUnknown
    }

    /// The bytes of a format's `AudioChannelLayout`, with its channel descriptions,
    /// or `nil` for mono, for stereo, and for a layout that names no speakers.
    private static func layoutData(of format: AVAudioFormat) -> Data? {
        guard format.channelCount > 2, let layout = format.channelLayout else { return nil }
        // The high half of a tag names the layout, and the low half is the number of channels.
        let name = layout.layoutTag & 0xFFFF_0000
        guard name != kAudioChannelLayoutTag_DiscreteInOrder, name != kAudioChannelLayoutTag_Unknown else {
            return nil
        }
        // `AudioChannelLayout.sizeInBytes(maximumDescriptions:)` stops the program for a layout without descriptions.
        let descriptions = MemoryLayout<AudioChannelLayout>.offset(of: \.mChannelDescriptions) ?? 0
        let count = Int(layout.layout.pointee.mNumberChannelDescriptions)
        let size = descriptions + count * MemoryLayout<AudioChannelDescription>.stride
        return Data(bytes: layout.layout, count: size)
    }

    /// Creates a file whose type comes from the path extension of its location.
    ///
    /// A file with three or more channels has the speaker layout of `format`.
    /// A CAF file holds every layout. A WAV file holds those whose channels are in the order of its channel mask,
    /// and `AVAudioFile` writes another layout there as discrete channels.
    ///
    /// WAV and CAF files hold Float32 samples, so they hold the isolator's output exactly.
    /// An M4A file holds AAC, which is smaller and not exact.
    static func create(_ url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        var settings: [String: Any] = [
            AVSampleRateKey: format.sampleRate,
            AVNumberOfChannelsKey: Int(format.channelCount),
        ]
        if let layout = layoutData(of: format) { settings[AVChannelLayoutKey] = layout }
        switch url.pathExtension.lowercased() {
        case "wav", "caf":
            settings[AVFormatIDKey] = kAudioFormatLinearPCM
            settings[AVLinearPCMBitDepthKey] = 32
            settings[AVLinearPCMIsFloatKey] = true
            settings[AVLinearPCMIsBigEndianKey] = false
            settings[AVLinearPCMIsNonInterleaved] = false
        case "m4a":
            settings[AVFormatIDKey] = kAudioFormatMPEG4AAC
        default:
            throw SoundIsolationError.unsupportedOutput(
                "\(url.lastPathComponent) must have the extension wav, caf, or m4a."
            )
        }
        do {
            return try AVAudioFile(
                forWriting: url,
                settings: settings,
                commonFormat: .pcmFormatFloat32,
                interleaved: false
            )
        } catch {
            if isFormatError(error) {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "\(url.lastPathComponent) does not support \(format.channelCount) channels at \(format.sampleRate) Hz."
                )
            }
            throw SoundIsolationError.backendFailure(underlying: error)
        }
    }
}

/// An output file that is written next to its destination and moved there after success.
///
/// Until the move, the destination is not opened or changed,
/// so a failure cannot damage a file that was there before.
struct StagedAudioFile {
    /// The location that the finished file replaces.
    let destination: URL
    /// The location of the file while it is written.
    ///
    /// It is in the destination's directory, so the move stays on one volume and is atomic.
    /// It keeps the destination's extension, which selects the file type.
    /// The rest of its name is not the destination's, which can already be as long as the volume allows.
    let temporary: URL
    private let file: AVAudioFile

    init(destination: URL, format: AVAudioFormat) throws {
        self.destination = destination
        self.temporary = destination.deletingLastPathComponent()
            .appending(path: ".AnySoundIsolator.\(UUID().uuidString)")
            .appendingPathExtension(destination.pathExtension)
        do {
            self.file = try AudioFile.create(temporary, format: format)
        } catch {
            // A failed creation can leave an empty file.
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
    }

    func write(_ buffer: AVAudioPCMBuffer) throws {
        do {
            try file.write(from: buffer)
        } catch {
            if AudioFile.isFormatError(error) {
                throw SoundIsolationError.unsupportedAudioFormat(
                    "\(destination.lastPathComponent) does not support the audio format."
                )
            }
            throw SoundIsolationError.backendFailure(underlying: error)
        }
    }

    /// Closes the file explicitly: a reference that is released late
    /// can leave the file open with its header unwritten.
    func close() {
        file.close()
    }

    /// Checks that the closed file opens and holds every frame that was written.
    ///
    /// `AVAudioFile.close()` reports no error, and a full disk can stop it.
    /// An M4A file gets its index at the close, so the file is then unreadable.
    func verify(frameCount: AVAudioFramePosition) throws {
        let length: AVAudioFramePosition
        do {
            let closed = try AVAudioFile(forReading: temporary)
            length = closed.length
            closed.close()
        } catch {
            throw SoundIsolationError.backendFailure(underlying: error)
        }
        guard length == frameCount else {
            throw SoundIsolationError(
                kind: .backendFailure,
                message: "\(destination.lastPathComponent) has \(length) of \(frameCount) frames after it was closed."
            )
        }
    }

    /// Moves the closed file to its destination, which replaces a file that is there.
    func replaceDestination() throws {
        guard rename(temporary.path, destination.path) == 0 else {
            throw SoundIsolationError.backendFailure(
                underlying: POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            )
        }
    }

    /// Closes and removes the temporary file. The destination does not change.
    func discard() {
        file.close()
        try? FileManager.default.removeItem(at: temporary)
    }
}
