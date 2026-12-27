import AVFoundation
import Foundation
import Synchronization
import Testing

@testable import AnySoundIsolator

/// Tests of file input and output. Each test writes its own files from signals made in code.
@Suite struct FileTests {
    /// `AVAudioFile` can return fewer frames from one read than the caller asked for,
    /// so these lengths are not multiples of its internal block.
    @Test(arguments: [1, 47_700, 48_000, 48_300, 70_000])
    func fileReaderReturnsEveryFrame(count: Int) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appending(path: "audio.wav")
        let samples = (0 ..< count).map { Float($0 % 100) / 100 }
        try TestAudio.write([samples], to: url)

        #expect(try await TestAudio.read(url) == [samples])
    }

    /// A CAF or M4A file that is cut short states more audio than it holds.
    /// The isolator reports that as an error and writes no output.
    /// (`AVAudioFile` reports the shorter length of a WAV file that is cut short, so that file is not an error.)
    @Test(arguments: ["caf", "m4a"])
    func fileCutShortIsAnError(type: String) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.\(type)")
        let file = try AudioFile.create(source, format: PCM.floatFormat(sampleRate: 48_000, channelCount: 1))
        try file.write(from: TestAudio.buffer([TestAudio.voice(seconds: 2)]))
        file.close()
        let size = try #require(try FileManager.default.attributesOfItem(atPath: source.path)[.size] as? Int)
        let handle = try FileHandle(forWritingTo: source)
        try handle.truncate(atOffset: UInt64(size / 2))
        try handle.close()

        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: directory.appending(path: "voice.wav"))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path) == ["source.\(type)"])
    }

    @Test(arguments: ["wav", "caf"])
    func fileOutputMatchesTheContract(type: String) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let voice = directory.appending(path: "voice.\(type)")
        let background = directory.appending(path: "background.\(type)")
        let input = [TestAudio.voice(seconds: 2.5, seed: 1), TestAudio.voice(seconds: 2.5, seed: 2)]
        try TestAudio.write(input, to: source)

        let isolator = SoundIsolator(model: StandInModel(gain: 0.25, latency: 999, blockSize: 5_000))
        let progress = Progress()
        try await isolator.isolate(
            contentsOf: source,
            to: voice,
            background: background,
            options: IsolationOptions(channelPolicy: .perChannel),
            progress: progress
        )

        let isolated = try await TestAudio.read(voice)
        let removed = try await TestAudio.read(background)
        #expect(isolated == input.map { channel in channel.map { $0 * 0.25 } })
        for channel in 0 ..< 2 {
            let sum = zip(isolated[channel], removed[channel]).map { $0 + $1 }
            #expect(TestAudio.maximumDifference(sum, input[channel]) < 1e-6)
        }
        #expect(progress.totalUnitCount == 120_000)
        #expect(progress.completedUnitCount == 120_000)

        // File streaming returns a sendable async sequence that can be consumed from a detached task.
        let stream = isolator.streamIsolation(
            contentsOf: source,
            options: IsolationOptions(channelPolicy: .perChannel)
        )
        let streamedFrames = try await Task.detached {
            var total: AVAudioFrameCount = 0
            for try await audio in stream {
                total += audio.buffer.frameLength
            }
            return total
        }.value
        #expect(streamedFrames == 120_000)
    }

    @Test(.knownStartFailure) func systemModelIsolatesAFile() async throws {
        try #require(SystemSoundIsolationModel().isAvailable)
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        let input = TestAudio.voice(seconds: 4, sampleRate: 16_000)
        try TestAudio.write([input], to: source, sampleRate: 16_000)

        let isolator = SoundIsolator()
        try await isolator.isolate(contentsOf: source, to: voice, background: background)

        let isolated = try await TestAudio.read(voice)[0]
        let removed = try await TestAudio.read(background)[0]
        #expect(isolated.count == input.count)
        #expect(abs(Alignment.lag(of: isolated, behind: input, maximumLag: 800)) <= 1)
        #expect(TestAudio.maximumDifference(zip(isolated, removed).map { $0 + $1 }, input) < 1e-6)

        // A file and a buffer of the same audio give the same samples, where the system's audio unit is repeatable.
        // Where it is not, a difference is a known issue; see `TestAudio.expectSameRender`.
        let whole = try await isolator.isolate(try TestAudio.buffer([input], sampleRate: 16_000))
        TestAudio.expectSameRender([isolated], TestAudio.channels(whole.buffer))
        let format = try AVAudioFile(forReading: voice).fileFormat
        #expect(format.sampleRate == 16_000)
        #expect(format.channelCount == 1)
    }

    @Test func compressedOutputHasTheInputLength() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let voice = directory.appending(path: "voice.m4a")
        let input = TestAudio.voice(seconds: 2)
        try TestAudio.write([input], to: source)

        try await SoundIsolator(model: StandInModel(gain: 1)).isolate(contentsOf: source, to: voice)

        let decoded = try await TestAudio.read(voice)[0]
        #expect(decoded.count == input.count)
        #expect(Alignment.lag(of: decoded, behind: input, maximumLag: 4_000) == 0)
    }

    @Test func compressedInputIsRead() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.m4a")
        let voice = directory.appending(path: "voice.wav")
        let input = TestAudio.voice(seconds: 2, sampleRate: 44_100)
        try TestAudio.write([input, input], to: source, sampleRate: 44_100)
        let decoded = try await TestAudio.read(source)

        try await SoundIsolator(model: StandInModel(gain: 1)).isolate(
            contentsOf: source,
            to: voice,
            options: IsolationOptions(channelPolicy: .perChannel)
        )

        #expect(try await TestAudio.read(voice) == decoded)
    }

    @Test func fourChannelFileKeepsItsChannels() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.caf")
        let voice = directory.appending(path: "voice.caf")
        let input = (1 ... 4).map { TestAudio.voice(seconds: 0.5, seed: UInt64($0)) }
        try TestAudio.write(input, to: source)

        let isolator = SoundIsolator(model: StandInModel(gain: 0.5))
        try await isolator.isolate(
            contentsOf: source,
            to: voice,
            options: IsolationOptions(channelPolicy: .perChannel)
        )
        #expect(try await TestAudio.read(voice) == input.map { channel in channel.map { $0 * 0.5 } })

        // By default, the four channels of the output hold the one result of the downmix.
        try await isolator.isolate(contentsOf: source, to: voice)
        let downmixed = try await TestAudio.read(voice)
        #expect(downmixed.count == 4)
        #expect(downmixed.allSatisfy { $0 == downmixed[0] })
        #expect(downmixed[0].count == input[0].count)
    }

    @Test func sourceIsNeverADestination() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let samples = TestAudio.voice(seconds: 0.5)
        try TestAudio.write([samples], to: source)

        await #expect {
            try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: source)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedOutput
        }
        #expect(try await TestAudio.read(source) == [samples])
    }

    @Test func failureLeavesNoOutputFile() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        try TestAudio.write([TestAudio.voice(seconds: 0.5)], to: source)
        let isolator = SoundIsolator(model: StandInModel(), isolating: .init(rawValue: "music"))

        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        await #expect {
            try await isolator.isolate(contentsOf: source, to: voice, background: background)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
        #expect(try Self.names(in: directory) == ["source.wav"])

        // A missing source or an empty source still rejects an unsupported sound and preserves existing files.
        let existing = Data("Keep me.".utf8)
        try existing.write(to: voice)
        let empty = directory.appending(path: "empty.wav")
        try TestAudio.write([[]], to: empty)
        await #expect {
            try await isolator.isolate(contentsOf: empty, to: voice)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
        await #expect {
            try await isolator.isolate(contentsOf: directory.appending(path: "missing.wav"), to: voice)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
        #expect(try Data(contentsOf: voice) == existing)
        try FileManager.default.removeItem(at: voice)
        try FileManager.default.removeItem(at: empty)

        // An output type that the isolator cannot write is an error before any work.
        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: directory.appending(path: "voice.mp3"))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedOutput
        }
        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: directory.appending(path: "missing.wav"), to: voice)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect(try Self.names(in: directory) == ["source.wav"])
    }

    // MARK: - Existing files at the destinations

    /// The names of everything in a directory, hidden files included, in order.
    private static func names(in directory: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
    }

    /// A directory with a source of two seconds and some text for a file that must not change.
    private static func workspace() throws -> (directory: URL, source: URL, text: Data) {
        let directory = try TestAudio.temporaryDirectory()
        let source = directory.appending(path: "source.wav")
        try TestAudio.write([TestAudio.voice(seconds: 2)], to: source)
        return (directory, source, Data("Notes that the isolator must keep.".utf8))
    }

    private static func isUnsupportedOutput(_ error: any Error) -> Bool {
        (error as? SoundIsolationError)?.kind == .unsupportedOutput
    }

    @Test func refusedOutputKeepsAnExistingFile() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let notes = directory.appending(path: "notes.txt")
        try text.write(to: notes)

        await #expect(throws: SoundIsolationError.self) {
            try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: notes)
        }
        #expect(try Data(contentsOf: notes) == text)
        #expect(try Self.names(in: directory) == ["notes.txt", "source.wav"])
    }

    @Test func refusedOutputKeepsAnExistingBackground() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let background = directory.appending(path: "background.wav")
        try text.write(to: background)

        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: directory.appending(path: "voice.mp3"), background: background)
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        #expect(try Data(contentsOf: background) == text)
        #expect(try Self.names(in: directory) == ["background.wav", "source.wav"])

        // A refused background keeps an existing output in the same way.
        let voice = directory.appending(path: "voice.wav")
        try text.write(to: voice)
        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: voice, background: directory.appending(path: "background.txt"))
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        #expect(try Data(contentsOf: voice) == text)
    }

    @Test(arguments: ["output", "output.wav"])
    func directoryAsOutputIsKept(name: String) async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let output = directory.appending(path: name, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
        let kept = output.appending(path: "kept.txt")
        try text.write(to: kept)
        let background = directory.appending(path: "background.wav")

        await #expect {
            try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: output)
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        // A directory is kept as a background also, and the output is not started.
        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: background, background: output)
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        #expect(try Data(contentsOf: kept) == text)
        #expect(try Self.names(in: directory) == [name, "source.wav"])
    }

    @Test func engineFailureAfterTheFirstWriteKeepsExistingFiles() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        try text.write(to: voice)
        try text.write(to: background)

        // The source has 96,000 frames in blocks of 32,768, so the third block fails
        // after the isolator wrote the first two. The temporary files exist at that time.
        let temporaryFiles = Mutex<[String]>([])
        let model = StandInModel(afterProcess: { frames in
            guard frames > 70_000 else { return }
            temporaryFiles.withLock { $0 = (try? Self.names(in: directory).filter { $0.hasPrefix(".") }) ?? [] }
            throw SoundIsolationError.backendFailure(underlying: CocoaError(.fileReadUnknown))
        })
        let progress = Progress()
        await #expect {
            try await SoundIsolator(model: model)
                .isolate(contentsOf: source, to: voice, background: background, progress: progress)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .backendFailure
        }
        #expect(progress.completedUnitCount > 0)
        #expect(temporaryFiles.withLock { $0.count } == 2)
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Data(contentsOf: background) == text)
        #expect(try Self.names(in: directory) == ["background.wav", "source.wav", "voice.wav"])
    }

    @Test func cancellationKeepsExistingFiles() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        try text.write(to: voice)

        // The engine cancels the task that calls it, after the isolator wrote the first block.
        let model = StandInModel(afterProcess: { frames in
            if frames > 40_000 { withUnsafeCurrentTask { $0?.cancel() } }
        })
        let progress = Progress()
        let task = Task {
            try await SoundIsolator(model: model)
                .isolate(contentsOf: source, to: voice, background: background, progress: progress)
        }
        await #expect(throws: CancellationError.self) {
            try await task.value
        }
        #expect(progress.completedUnitCount > 0)
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Self.names(in: directory) == ["source.wav", "voice.wav"])

        // A call that is already cancelled on entry does not open or stage files.
        let beforeStart = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try await SoundIsolator(model: StandInModel())
                .isolate(
                    contentsOf: directory.appending(path: "missing.wav"),
                    to: voice,
                    background: background
                )
        }
        await #expect(throws: CancellationError.self) { try await beforeStart.value }
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Self.names(in: directory) == ["source.wav", "voice.wav"])

        // Cancellation during `finish()` prevents replacing either destination.
        let cancelAtEnd = StandInModel(afterFinish: { withUnsafeCurrentTask { $0?.cancel() } })
        let duringFinish = Task {
            try await SoundIsolator(model: cancelAtEnd)
                .isolate(contentsOf: source, to: voice, background: background)
        }
        await #expect(throws: CancellationError.self) { try await duringFinish.value }
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Self.names(in: directory) == ["source.wav", "voice.wav"])

        // Cancellation after `finish()` completes and staged files are closed (right before rename)
        // prevents replacing either destination and discards temporary files.
        try text.write(to: background)
        let duringClose = Task {
            try await SoundIsolator(model: StandInModel()).isolate(
                contentsOf: source,
                to: voice,
                background: background,
                afterClose: { withUnsafeCurrentTask { $0?.cancel() } }
            )
        }
        await #expect(throws: CancellationError.self) { try await duringClose.value }
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Data(contentsOf: background) == text)
        #expect(try Self.names(in: directory) == ["background.wav", "source.wav", "voice.wav"])
    }

    @Test func successReplacesExistingFiles() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.caf")
        try text.write(to: voice)
        try text.write(to: background)

        try await SoundIsolator(model: StandInModel())
            .isolate(contentsOf: source, to: voice, background: background)
        let input = try await TestAudio.read(source)
        #expect(try await TestAudio.read(voice) == input.map { channel in channel.map { $0 * 0.5 } })
        #expect(try await TestAudio.read(background)[0].count == input[0].count)
        #expect(try Self.names(in: directory) == ["background.caf", "source.wav", "voice.wav"])
    }

    @Test func failedSecondMoveKeepsTheDestination() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        try text.write(to: background)

        // The destination becomes a directory during the work, so its move fails.
        // The background moves first, as the documentation says.
        let model = StandInModel(afterProcess: { _ in
            try? FileManager.default.createDirectory(at: voice, withIntermediateDirectories: false)
        })
        await #expect {
            try await SoundIsolator(model: model).isolate(contentsOf: source, to: voice, background: background)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .backendFailure
        }
        #expect(try Self.names(in: directory) == ["background.wav", "source.wav", "voice.wav"])
        #expect(try Self.names(in: voice).isEmpty)
        let input = try await TestAudio.read(source)
        #expect(try await TestAudio.read(background)[0].count == input[0].count)
    }

    @Test func linksToTheSourceAreNotDestinations() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let original = try Data(contentsOf: source)
        let hardLink = directory.appending(path: "hard.wav")
        let symbolicLink = directory.appending(path: "symbolic.wav")
        try FileManager.default.linkItem(at: source, to: hardLink)
        try FileManager.default.createSymbolicLink(at: symbolicLink, withDestinationURL: source)

        for link in [hardLink, symbolicLink] {
            await #expect {
                try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: link)
            } throws: {
                Self.isUnsupportedOutput($0)
            }
            await #expect {
                try await SoundIsolator(model: StandInModel())
                    .isolate(contentsOf: source, to: directory.appending(path: "voice.wav"), background: link)
            } throws: {
                Self.isUnsupportedOutput($0)
            }
        }
        #expect(try Data(contentsOf: source) == original)
        #expect(try Self.names(in: directory) == ["hard.wav", "source.wav", "symbolic.wav"])
    }

    /// A symbolic link destination must keep the requested extension, ignoring case,
    /// so writing through `voice.wav` cannot silently encode AAC into `clip.m4a`.
    @Test func symbolicLinkDestinationMustMatchExtension() async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let m4aTarget = directory.appending(path: "clip.m4a")
        try text.write(to: m4aTarget)
        let mismatchedLink = directory.appending(path: "voice.wav")
        try FileManager.default.createSymbolicLink(at: mismatchedLink, withDestinationURL: m4aTarget)

        // Rejected as primary destination.
        await #expect {
            try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: mismatchedLink)
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        // Rejected as background destination.
        await #expect {
            try await SoundIsolator(model: StandInModel())
                .isolate(contentsOf: source, to: directory.appending(path: "ok.wav"), background: mismatchedLink)
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        #expect(try Data(contentsOf: m4aTarget) == text)
        #expect(!FileManager.default.fileExists(atPath: directory.appending(path: "ok.wav").path))

        // Same extension ignoring case succeeds and replaces the target through the link.
        let upperTarget = directory.appending(path: "TARGET.WAV")
        try text.write(to: upperTarget)
        let matchingLink = directory.appending(path: "same.wav")
        try FileManager.default.createSymbolicLink(at: matchingLink, withDestinationURL: upperTarget)
        let bgTarget = directory.appending(path: "BG.CAF")
        try text.write(to: bgTarget)
        let bgLink = directory.appending(path: "bg-link.caf")
        try FileManager.default.createSymbolicLink(at: bgLink, withDestinationURL: bgTarget)

        try await SoundIsolator(model: StandInModel())
            .isolate(contentsOf: source, to: matchingLink, background: bgLink)
        let input = try await TestAudio.read(source)
        #expect(try await TestAudio.read(upperTarget) == input.map { channel in channel.map { $0 * 0.5 } })
        #expect(try await TestAudio.read(bgTarget)[0].count == input[0].count)
    }

    /// The close of a file reports no error, so the isolator checks each closed file before it replaces anything.
    /// The test puts back the bytes from before the close, as a full disk leaves them.
    /// An M4A file gets its index at the close, and a CAF file its length, so neither is then complete.
    @Test(arguments: ["isolated", "background"])
    func fileThatCloseLeavesIncompleteDoesNotReplaceTheDestination(incomplete: String) async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        // The types differ, so the extension finds the temporary file.
        let isIsolated = incomplete == "isolated"
        let voice = directory.appending(path: isIsolated ? "voice.m4a" : "voice.wav")
        let background = directory.appending(path: isIsolated ? "background.wav" : "background.m4a")
        try text.write(to: voice)
        try text.write(to: background)

        let beforeClose = Mutex<(url: URL, data: Data)?>(nil)
        await #expect {
            try await SoundIsolator(model: StandInModel()).isolate(
                contentsOf: source,
                to: voice,
                background: background,
                afterWrite: {
                    let names = (try? Self.names(in: directory)) ?? []
                    guard let name = names.first(where: { $0.hasPrefix(".") && $0.hasSuffix(".m4a") }) else { return }
                    let url = directory.appending(path: name)
                    guard let data = try? Data(contentsOf: url) else { return }
                    beforeClose.withLock { $0 = (url, data) }
                },
                afterClose: {
                    guard let (url, data) = beforeClose.withLock({ $0 }) else { return }
                    try? data.write(to: url)
                }
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .backendFailure
        }
        #expect(beforeClose.withLock { $0 } != nil)
        #expect(try Data(contentsOf: voice) == text)
        #expect(try Data(contentsOf: background) == text)
        #expect(
            try Self.names(in: directory)
                == [background.lastPathComponent, "source.wav", voice.lastPathComponent]
        )
    }

    /// The check of a closed file accepts each type at lengths around the AAC packet of 1,024 frames.
    @Test(arguments: ["wav", "caf", "m4a"], [0, 1, 1_023, 1_024, 1_025, 47_700])
    func shortOutputHasTheInputLength(type: String, count: Int) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let voice = directory.appending(path: "voice.\(type)")
        try TestAudio.write([Array(TestAudio.voice(seconds: 1).prefix(count))], to: source)

        try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: voice)
        #expect(try AVAudioFile(forReading: voice).length == AVAudioFramePosition(count))
    }

    /// Output with three or more channels has the source's speaker layout,
    /// so that a player puts the center and the surround channels where the source has them.
    @Test(arguments: ["wav", "caf"], [kAudioChannelLayoutTag_MPEG_5_1_A, kAudioChannelLayoutTag_MPEG_3_0_A])
    func outputKeepsTheChannelLayout(type: String, tag: AudioChannelLayoutTag) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.caf")
        let voice = directory.appending(path: "voice.\(type)")
        let background = directory.appending(path: "background.\(type)")
        let layout = try #require(AVAudioChannelLayout(layoutTag: tag))
        try Self.write(layout: layout, to: source)

        try await SoundIsolator(model: StandInModel()).isolate(
            contentsOf: source,
            to: voice,
            background: background,
            options: IsolationOptions(channelPolicy: .perChannel)
        )
        for output in [voice, background] {
            #expect(try AVAudioFile(forReading: output).processingFormat.channelLayout?.layoutTag == tag)
        }
        let input = try await TestAudio.read(source)
        #expect(try await TestAudio.read(voice) == input.map { channel in channel.map { $0 * 0.5 } })
    }

    /// A layout that describes each channel, instead of a tag, keeps its descriptions.
    @Test func outputKeepsChannelDescriptions() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.caf")
        let voice = directory.appending(path: "voice.caf")
        let labels = [kAudioChannelLabel_Left, kAudioChannelLabel_Right, kAudioChannelLabel_LFEScreen]
        let list = AudioChannelLayout.allocate(maximumDescriptions: labels.count)
        defer { free(list.unsafeMutablePointer) }
        list.unsafeMutablePointer.pointee.mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions
        for (index, label) in labels.enumerated() { list[index].mChannelLabel = label }
        let layout = AVAudioChannelLayout(layout: list.unsafePointer)
        try Self.write(layout: layout, to: source)

        try await SoundIsolator(model: StandInModel()).isolate(contentsOf: source, to: voice)
        let input = try #require(try AVAudioFile(forReading: source).processingFormat.channelLayout)
        #expect(input.layoutTag == kAudioChannelLayoutTag_UseChannelDescriptions)
        #expect(try AVAudioFile(forReading: voice).processingFormat.channelLayout == input)
    }

    /// Writes a short CAF file with a channel layout, without the package's own writer.
    private static func write(layout: AVAudioChannelLayout, to url: URL) throws {
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            interleaved: false,
            channelLayout: layout
        )
        let channels = (0 ..< Int(format.channelCount)).map { TestAudio.voice(seconds: 0.1, seed: UInt64($0 + 1)) }
        let file = try AVAudioFile(
            forWriting: url,
            settings: format.settings,
            commonFormat: .pcmFormatFloat32,
            interleaved: false
        )
        try file.write(from: PCM.buffer(from: AudioSamples(channels: channels), format: format))
        file.close()
        // The test means nothing if the source has no layout of its own.
        let tag = try AVAudioFile(forReading: url).processingFormat.channelLayout?.layoutTag
        guard tag == layout.layoutTag else { throw CocoaError(.fileWriteUnknown) }
    }

    /// A link to a file that does not exist yet stays, and the output goes to the file that it names.
    /// The links here have relative targets, one goes through another link, and one is in a linked directory.
    @Test func brokenLinkDestinationCreatesItsTarget() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let files = FileManager.default
        let nested = directory.appending(path: "a/b", directoryHint: .isDirectory)
        try files.createDirectory(at: nested, withIntermediateDirectories: true)
        let linkedDirectory = directory.appending(path: "linked")
        try files.createSymbolicLink(atPath: linkedDirectory.path, withDestinationPath: "a/b")
        let voice = directory.appending(path: "voice.wav")
        try files.createSymbolicLink(atPath: voice.path, withDestinationPath: "second.wav")
        let second = directory.appending(path: "second.wav")
        try files.createSymbolicLink(atPath: second.path, withDestinationPath: "real.wav")
        // From `a/b`, the target is in `a`. From the path of the link to the directory, it would be elsewhere.
        let background = linkedDirectory.appending(path: "background.wav")
        try files.createSymbolicLink(atPath: background.path, withDestinationPath: "../real.wav")

        try await SoundIsolator(model: StandInModel())
            .isolate(contentsOf: source, to: voice, background: background)
        #expect(try files.destinationOfSymbolicLink(atPath: voice.path) == "second.wav")
        #expect(try files.destinationOfSymbolicLink(atPath: second.path) == "real.wav")
        #expect(try files.destinationOfSymbolicLink(atPath: background.path) == "../real.wav")
        let input = try await TestAudio.read(source)
        #expect(
            try await TestAudio.read(directory.appending(path: "real.wav"))
                == input.map { channel in channel.map { $0 * 0.5 } }
        )
        #expect(try await TestAudio.read(directory.appending(path: "a/real.wav"))[0].count == input[0].count)
    }

    /// A `..` after a link to a directory is the parent of the directory that the link names,
    /// in the target of a link and in the destination itself. A file with the same name beside the link stays.
    @Test(arguments: ["out.wav", "sub/../x.wav"])
    func parentOfALinkedDirectoryIsResolved(name: String) async throws {
        let (directory, source, text) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let files = FileManager.default
        try files.createDirectory(at: directory.appending(path: "other/deep"), withIntermediateDirectories: true)
        try files.createSymbolicLink(
            atPath: directory.appending(path: "sub").path,
            withDestinationPath: "other/deep"
        )
        try files.createSymbolicLink(
            atPath: directory.appending(path: "out.wav").path,
            withDestinationPath: "sub/../x.wav"
        )
        let unrelated = directory.appending(path: "x.wav")
        try text.write(to: unrelated)

        try await SoundIsolator(model: StandInModel())
            .isolate(contentsOf: source, to: directory.appending(path: name))
        #expect(try Data(contentsOf: unrelated) == text)
        let input = try await TestAudio.read(source)
        #expect(
            try await TestAudio.read(directory.appending(path: "other/x.wav"))
                == input.map { channel in channel.map { $0 * 0.5 } }
        )
    }

    /// A chain can have 32 links, as many as macOS follows.
    @Test(arguments: [32, 33])
    func linkChainHasTheLimitOfTheSystem(count: Int) async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        for index in 1 ... count {
            try FileManager.default.createSymbolicLink(
                atPath: directory.appending(path: "\(index).wav").path,
                withDestinationPath: "\(index - 1).wav"
            )
        }
        let isolator = SoundIsolator(model: StandInModel())
        let last = directory.appending(path: "\(count).wav")
        if count == 32 {
            try await isolator.isolate(contentsOf: source, to: last)
        } else {
            await #expect {
                try await isolator.isolate(contentsOf: source, to: last)
            } throws: {
                Self.isUnsupportedOutput($0)
            }
        }
        #expect(FileManager.default.fileExists(atPath: directory.appending(path: "0.wav").path) == (count == 32))
    }

    /// The checks of a destination apply to the target of a broken link,
    /// and links that name each other are refused.
    @Test func brokenLinkDestinationIsChecked() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        func link(_ name: String, to target: String) throws -> URL {
            let url = directory.appending(path: name)
            try FileManager.default.createSymbolicLink(atPath: url.path, withDestinationPath: target)
            return url
        }
        let otherType = try link("other-type.wav", to: "clip.m4a")
        let loop = try link("loop.wav", to: "pool.wav")
        _ = try link("pool.wav", to: "loop.wav")
        let real = try link("link.wav", to: "real.wav")
        let before = try Self.names(in: directory)

        let isolator = SoundIsolator(model: StandInModel())
        for destination in [otherType, loop] {
            await #expect {
                try await isolator.isolate(contentsOf: source, to: destination)
            } throws: {
                Self.isUnsupportedOutput($0)
            }
        }
        // The link and its target are one file.
        await #expect {
            try await isolator
                .isolate(contentsOf: source, to: real, background: directory.appending(path: "real.wav"))
        } throws: {
            Self.isUnsupportedOutput($0)
        }
        #expect(try Self.names(in: directory) == before)
    }

    /// The temporary file's name does not depend on the destination's,
    /// so every name that the volume accepts for the destination works.
    @Test(arguments: [217, 218, 255])
    func longDestinationNameIsAccepted(byteCount: Int) async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let name = String(repeating: "v", count: byteCount - 4) + ".wav"
        try await SoundIsolator(model: StandInModel())
            .isolate(contentsOf: source, to: directory.appending(path: name))
        #expect(try Self.names(in: directory) == ["source.wav", name])
    }

    /// Unsupported AAC encoder formats are reported as `unsupportedAudioFormat` before staging files,
    /// distinct from I/O errors such as an unwritable directory (`backendFailure`).
    @Test func encoderFormatRefusalIsDistinctFromIOFailure() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }

        // 96 kHz mono is valid WAV/CAF but unsupported by AAC encoding.
        let highRateSource = directory.appending(path: "source96k.wav")
        try TestAudio.write(
            [TestAudio.voice(seconds: 0.25, sampleRate: 96_000)],
            to: highRateSource,
            sampleRate: 96_000
        )
        let voiceM4A = directory.appending(path: "voice.m4a")
        let backgroundM4A = directory.appending(path: "background.m4a")
        let voiceWAV = directory.appending(path: "voice.wav")

        let executors = Counter()
        let isolator = SoundIsolator(model: StandInModel(executors: executors))

        await #expect {
            try await isolator.isolate(contentsOf: highRateSource, to: voiceM4A)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        // Background AAC format refusal also happens before staging the WAV destination or running the model.
        await #expect {
            try await isolator.isolate(contentsOf: highRateSource, to: voiceWAV, background: backgroundM4A)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }

        // 3-channel audio is unsupported for AAC with these settings.
        let threeChannelSource = directory.appending(path: "source3ch.caf")
        let ch = TestAudio.voice(seconds: 0.25)
        try TestAudio.write([ch, ch, ch], to: threeChannelSource)
        await #expect {
            try await isolator.isolate(contentsOf: threeChannelSource, to: voiceM4A)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect(await executors.value == 0)
        #expect(try Self.names(in: directory) == ["source3ch.caf", "source96k.wav"])

        // An unwritable directory produces `backendFailure`, not `unsupportedAudioFormat`.
        let validSource = directory.appending(path: "source48k.wav")
        try TestAudio.write([ch], to: validSource)
        let readOnly = directory.appending(path: "readonly", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: readOnly, withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.posixPermissions: 0o555], ofItemAtPath: readOnly.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: readOnly.path) }

        for name in ["out.wav", "out.m4a"] {
            await #expect {
                try await isolator.isolate(contentsOf: validSource, to: readOnly.appending(path: name))
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .backendFailure
            }
        }

        // Pairing an unwritable WAV destination with an unsupported 96 kHz AAC background proves
        // format validation runs before staging the first file (staging WAV would throw `backendFailure`).
        await #expect {
            try await isolator.isolate(
                contentsOf: highRateSource,
                to: readOnly.appending(path: "out.wav"),
                background: backgroundM4A
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
    }

    /// WAV rejects fractional sample rates (which its whole-hertz header would truncate) while CAF preserves them,
    /// and format-error classification checks error domains without trapping on out-of-range codes.
    @Test func fractionalSampleRateAndErrorDomainClassification() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let fractionalRate = 44_100.5
        let source = directory.appending(path: "source.caf")
        let samples = Array(TestAudio.voice(seconds: 0.1, sampleRate: fractionalRate))
        try TestAudio.write([samples], to: source, sampleRate: fractionalRate)

        let isolator = SoundIsolator(model: StandInModel(gain: 1))
        let wavOut = directory.appending(path: "out.wav")
        await #expect {
            try await isolator.isolate(contentsOf: source, to: wavOut)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect(!FileManager.default.fileExists(atPath: wavOut.path))

        let cafOut = directory.appending(path: "out.caf")
        try await isolator.isolate(contentsOf: source, to: cafOut)
        let header = try AVAudioFile(forReading: cafOut).fileFormat
        #expect(header.sampleRate == fractionalRate)

        // Format-error classification matches known audio domains and ignores unrelated domains or huge codes.
        #expect(
            AudioFile.isFormatError(
                NSError(domain: "com.apple.coreaudio.avfaudio", code: Int(kExtAudioFileError_MaxPacketSizeUnknown))
            )
        )
        #expect(
            AudioFile.isFormatError(
                NSError(domain: NSOSStatusErrorDomain, code: Int(kAudioFormatUnsupportedDataFormatError))
            )
        )
        #expect(
            !AudioFile.isFormatError(
                NSError(domain: NSCocoaErrorDomain, code: Int(kExtAudioFileError_MaxPacketSizeUnknown))
            )
        )
        #expect(!AudioFile.isFormatError(NSError(domain: "com.apple.coreaudio.avfaudio", code: Int.max)))
        #expect(!AudioFile.isFormatError(NSError(domain: "com.apple.coreaudio.avfaudio", code: -54)))
    }

    /// Both 0-frame and 1-frame files with an unsupported rate are rejected before staging or executor creation,
    /// preserving existing destinations for file isolation and failing for empty file streams too.
    @Test(arguments: [0, 1])
    func unsupportedRateFileIsRejectedBeforeStaging(frameCount: Int) async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source44k.wav")
        let samples = Array(TestAudio.voice(seconds: 0.1, sampleRate: 44_100).prefix(frameCount))
        try TestAudio.write([samples], to: source, sampleRate: 44_100)

        let voice = directory.appending(path: "voice.wav")
        let background = directory.appending(path: "background.wav")
        let keptVoice = Data("Existing voice.".utf8)
        let keptBackground = Data("Existing background.".utf8)
        try keptVoice.write(to: voice)
        try keptBackground.write(to: background)

        let executors = Counter()
        let fixed48NoResample = SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .fixed(48_000),
            nativeChannels: .exact(1),
            resamplesOtherSampleRates: false,
            supportsChannelPolicy: true
        )
        let isolator = SoundIsolator(
            model: StandInModel(
                sampleRate: 48_000,
                channelCount: 1,
                customCapabilities: fixed48NoResample,
                executors: executors
            )
        )

        await #expect {
            try await isolator.isolate(contentsOf: source, to: voice, background: background)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect(await executors.value == 0)
        #expect(try Data(contentsOf: voice) == keptVoice)
        #expect(try Data(contentsOf: background) == keptBackground)
        #expect(try Self.names(in: directory) == ["background.wav", "source44k.wav", "voice.wav"])

        // Using an unwritable destination directory distinguishes pre-staging validation (`.unsupportedAudioFormat`)
        // from a staging failure (`.backendFailure`) even for 0-frame files.
        let unwritableDirectory = directory.appending(path: "read-only", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: unwritableDirectory, withIntermediateDirectories: true)
        #expect(chmod(unwritableDirectory.path, 0o500) == 0)
        defer { _ = chmod(unwritableDirectory.path, 0o700) }
        await #expect {
            try await isolator.isolate(
                contentsOf: source,
                to: unwritableDirectory.appending(path: "voice.wav")
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }

        // File streaming also rejects an empty or 1-frame file whose header violates model capabilities.
        await #expect {
            for try await _ in isolator.streamIsolation(contentsOf: source) {}
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect(await executors.value == 0)
    }

    /// A file stream captures model capabilities when iteration starts (not when the sequence is created),
    /// so empty and nonempty files see the same capabilities if the model changes in between.
    @Test(arguments: [0, 1])
    func fileStreamUsesIterationTimeCapabilitiesConsistently(frameCount: Int) async throws {
        final class DynamicCapabilitiesModel: SoundIsolationModel {
            let capabilitiesBox: Mutex<SoundIsolationCapabilities>
            var availability: Availability<Never> { .available }
            var capabilities: SoundIsolationCapabilities { capabilitiesBox.withLock { $0 } }

            init(_ initial: SoundIsolationCapabilities) {
                capabilitiesBox = Mutex(initial)
            }

            func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
                try request.validate(for: capabilities)
                return StandInExecutor(
                    sampleRate: request.sampleRate,
                    channelCount: request.channelCount,
                    latency: 0,
                    gain: 1,
                    blockSize: 1,
                    extraFrames: 0,
                    afterProcess: nil,
                    afterFinish: nil
                )
            }
        }

        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source44k.wav")
        let samples = Array(TestAudio.voice(seconds: 0.1, sampleRate: 44_100).prefix(frameCount))
        try TestAudio.write([samples], to: source, sampleRate: 44_100)

        let model = DynamicCapabilitiesModel(
            SoundIsolationCapabilities(
                sounds: [.voice],
                nativeSampleRates: .set([44_100, 48_000]),
                nativeChannels: .exact(1),
                resamplesOtherSampleRates: false,
                supportsChannelPolicy: true
            )
        )
        let stream = SoundIsolator(model: model).streamIsolation(contentsOf: source)

        // Drop 44.1 kHz support after creating the sequence and before iterating.
        model.capabilitiesBox.withLock {
            $0 = SoundIsolationCapabilities(
                sounds: [.voice],
                nativeSampleRates: .fixed(48_000),
                nativeChannels: .exact(1),
                resamplesOtherSampleRates: false,
                supportsChannelPolicy: true
            )
        }

        await #expect {
            for try await _ in stream {}
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
    }

    /// A background difference that overflows Float32 fails file isolation with `.invalidResult`
    /// and preserves both existing destination files without leaving staged temporary files behind.
    @Test func backgroundDifferenceOverflowPreservesExistingFiles() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.caf")
        try TestAudio.write([[Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude]], to: source)

        let voice = directory.appending(path: "voice.caf")
        let background = directory.appending(path: "background.caf")
        let keptVoice = Data("Existing voice.".utf8)
        let keptBackground = Data("Existing background.".utf8)
        try keptVoice.write(to: voice)
        try keptBackground.write(to: background)

        let isolator = SoundIsolator(model: StandInModel(gain: -1))
        await #expect {
            try await isolator.isolate(contentsOf: source, to: voice, background: background)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
        #expect(try Data(contentsOf: voice) == keptVoice)
        #expect(try Data(contentsOf: background) == keptBackground)
        #expect(try Self.names(in: directory) == ["background.caf", "source.caf", "voice.caf"])
    }

    /// Production file isolation reuses one open `AudioFileReader` after header validation, so replacing
    /// the source path between header validation and block reading still isolates the originally validated audio.
    @Test func sharedReaderReadsOriginalOpenFileAfterPathReplacement() async throws {
        let directory = try TestAudio.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "source.wav")
        let voice = directory.appending(path: "voice.wav")
        let original = TestAudio.voice(seconds: 0.2, sampleRate: 48_000, seed: 1)
        let replacement = TestAudio.voice(seconds: 0.2, sampleRate: 44_100, seed: 2)
        try TestAudio.write([original], to: source, sampleRate: 48_000)

        let replacementFile = directory.appending(path: "replacement.wav")
        try TestAudio.write([replacement], to: replacementFile, sampleRate: 44_100)

        let replacementError = Mutex<(any Error)?>(nil)
        let didReplace = Mutex(false)
        let isolator = SoundIsolator(model: StandInModel(gain: 1))
        try await isolator.isolate(contentsOf: source, to: voice) {
            // Atomically replace `source` on disk after header validation and before block reading.
            do {
                _ = try FileManager.default.replaceItemAt(source, withItemAt: replacementFile)
                didReplace.withLock { $0 = true }
            } catch {
                replacementError.withLock { $0 = error }
            }
        }
        #expect(replacementError.withLock { $0 } == nil)
        #expect(didReplace.withLock { $0 })
        #expect(try await TestAudio.read(source) == [replacement])
        #expect(try await TestAudio.read(voice) == [original])
    }

    /// Two new names that the volume treats as one name are one destination,
    /// because the second move would replace the first.
    @Test func namesThatTheVolumeTreatsAsOneAreOneFile() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let ignoresCase =
            try directory.resourceValues(forKeys: [.volumeSupportsCaseSensitiveNamesKey])
            .volumeSupportsCaseSensitiveNames == false
        // APFS and HFS+ treat names with one character in its composed and decomposed forms as one name.
        let pairs = [
            ("Voice.wav", "voice.wav", ignoresCase),
            ("caf\u{E9}.wav", "cafe\u{301}.wav", true),
        ]
        for (first, second, isOneFile) in pairs {
            let voice = directory.appending(path: first)
            let background = directory.appending(path: second)
            if isOneFile {
                await #expect {
                    try await SoundIsolator(model: StandInModel())
                        .isolate(contentsOf: source, to: voice, background: background)
                } throws: {
                    Self.isUnsupportedOutput($0)
                }
                #expect(try Self.names(in: directory) == ["source.wav"])
            } else {
                try await SoundIsolator(model: StandInModel())
                    .isolate(contentsOf: source, to: voice, background: background)
                #expect(try Self.names(in: directory).count == 3)
                try FileManager.default.removeItem(at: voice)
                try FileManager.default.removeItem(at: background)
            }
        }
    }

    /// The file iterator ends for good after an error or the end of the file,
    /// as `AsyncIteratorProtocol` requires.
    @Test func fileIteratorStaysFinished() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }

        // After an error, the iterator does not try again, even when the file appears.
        let missing = directory.appending(path: "missing.wav")
        var failed = AudioFileBuffers(url: missing).makeAsyncIterator()
        await #expect {
            _ = try await failed.next()
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        try FileManager.default.copyItem(at: source, to: missing)
        #expect(try await failed.next() == nil)

        // After the end, a cancelled task gets `nil`, not `CancellationError`.
        let frames = try await Task {
            var iterator = AudioFileBuffers(url: source, blockSize: 40_000).makeAsyncIterator()
            var frames = 0
            while let input = try await iterator.next() {
                frames += Int(input.buffer.frameLength)
            }
            withUnsafeCurrentTask { $0?.cancel() }
            #expect(try await iterator.next() == nil)
            return frames
        }.value
        #expect(frames == 96_000)

        // Cancellation is an error that ends the iteration too.
        let afterCancellation = try await Task {
            var iterator = AudioFileBuffers(url: source).makeAsyncIterator()
            withUnsafeCurrentTask { $0?.cancel() }
            await #expect(throws: CancellationError.self) { _ = try await iterator.next() }
            return try await iterator.next() == nil
        }.value
        #expect(afterCancellation)
    }

    /// A consumer on the main actor does not open or read the file there:
    /// the read waits for the iterator's queue, and the main actor is free in the meantime.
    @MainActor @Test func fileIteratorReadsOffTheConsumersActor() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let queue = DispatchSerialQueue(label: "AnySoundIsolatorTests.file")
        queue.suspend()
        var isSuspended = true
        defer { if isSuspended { queue.resume() } }

        let marks = CallMarks()
        let consumer = Task { @MainActor in
            var iterator = AudioFileBuffers.AsyncIterator(url: source, blockSize: 40_000, queue: queue)
            marks.hasStarted = true
            defer { marks.hasReturned = true }
            var frames: [AVAudioFrameCount] = []
            while let input = try await iterator.next() {
                frames.append(input.buffer.frameLength)
            }
            return frames
        }
        try await waitUntil("the consumer starts") { marks.hasStarted }
        #expect(!marks.hasReturned)
        queue.resume()
        isSuspended = false
        // A read can return fewer frames than the block size, so check the blocks and the total.
        let frames = try await consumer.value
        #expect(frames.count == 3)
        #expect(frames.allSatisfy { $0 <= 40_000 })
        #expect(frames.reduce(0, +) == 96_000)
    }

    /// The copies of an iterator share one reader and its end state.
    /// After one copy reaches the end or an error, another copy does not open the file again.
    @Test func copiedFileIteratorDoesNotReadTheFileAgain() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        var first = AudioFileBuffers.AsyncIterator(url: source, blockSize: 40_000)
        var second = first
        var frames: AVAudioFrameCount = 0
        while let input = try await first.next() {
            frames += input.buffer.frameLength
        }
        #expect(frames == 96_000)
        let afterEnd = try await second.next()
        #expect(afterEnd == nil)

        var failing = AudioFileBuffers.AsyncIterator(url: directory.appending(path: "absent.wav"), blockSize: 40_000)
        var copy = failing
        do {
            _ = try await failing.next()
            Issue.record("A file that is absent must give an error.")
        } catch {}
        let afterError = try await copy.next()
        #expect(afterError == nil)

        // A new iterator of the sequence starts the file again.
        var fresh = AudioFileBuffers(url: source, blockSize: 40_000).makeAsyncIterator()
        let start = try await fresh.next()
        #expect(start != nil)
    }

    /// Copying the public file stream iterator before reading shares its completion state,
    /// while a separate `makeAsyncIterator()` call reads the file independently from the start.
    @Test func copiedPublicFileStreamIteratorStaysFinished() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }
        let executors = Counter()
        let stream = SoundIsolator(model: StandInModel(executors: executors)).streamIsolation(contentsOf: source)

        var first = stream.makeAsyncIterator()
        var copy = first
        var frames: AVAudioFrameCount = 0
        while let piece = try await first.next() {
            frames += piece.buffer.frameLength
        }
        #expect(frames == 96_000)
        #expect(await executors.value == 1)

        // Advancing the pre-read copy returns `nil` without opening another reader or trapping.
        #expect(try await copy.next() == nil)
        #expect(await executors.value == 1)

        // A new iterator from the same sequence runs independently.
        var independent = stream.makeAsyncIterator()
        var secondFrames: AVAudioFrameCount = 0
        while let piece = try await independent.next() {
            secondFrames += piece.buffer.frameLength
        }
        #expect(secondFrames == 96_000)
        #expect(await executors.value == 2)
    }

    /// When an engine fails before EOF, keeping the stream iterator alive does not keep the source file open.
    @Test func failedFileStreamIteratorClosesSourceFile() async throws {
        let (directory, source, _) = try Self.workspace()
        defer { try? FileManager.default.removeItem(at: directory) }

        struct EngineFailure: Error {}
        let openedDuringProcessing = Mutex<Set<Int32>>([])
        let model = StandInModel(afterProcess: { frames in
            if frames > 10_000 {
                let descriptors = Self.openDescriptors(forFile: source)
                openedDuringProcessing.withLock { $0 = descriptors }
                throw EngineFailure()
            }
        })
        var iterator = SoundIsolator(model: model).streamIsolation(contentsOf: source).makeAsyncIterator()
        await #expect {
            while try await iterator.next() != nil {}
        } throws: { error in
            guard let error = error as? SoundIsolationError, error.kind == .backendFailure else { return false }
            return error.underlyingError is EngineFailure
        }

        // Confirm we observed the open descriptor during processing, and that it is closed while `iterator` stays alive.
        let activeFDs = openedDuringProcessing.withLock { $0 }
        #expect(!activeFDs.isEmpty)
        let remaining = Self.openDescriptors(forFile: source)
        #expect(remaining.isDisjoint(with: activeFDs))
        #expect(remaining.isEmpty)
        withExtendedLifetime(iterator) {}
    }

    private static func openDescriptors(forFile url: URL) -> Set<Int32> {
        var target = stat()
        guard stat(url.path, &target) == 0 else { return [] }
        let limit = min(max(Int(getdtablesize()), 256), 16_384)
        var matched: Set<Int32> = []
        for fd in Int32(3) ..< Int32(limit) {
            var info = stat()
            if fstat(fd, &info) == 0, info.st_dev == target.st_dev, info.st_ino == target.st_ino {
                matched.insert(fd)
            }
        }
        return matched
    }
}
