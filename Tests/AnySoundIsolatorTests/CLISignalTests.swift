#if os(macOS)
    import Darwin
    import Foundation
    import Testing

    @testable import AnySoundIsolator

    /// Subprocess tests of `silence`'s signal handling and cleanup.
    ///
    /// The tests wait for events of the file system and of the process, not for a time.
    /// On a busy machine, the command and the test's task can each wait tens of seconds for a thread.
    /// The time limit of the suite cancels a wait that does not end.
    @Suite(.enabled(if: SystemSoundIsolationModel().isAvailable), .timeLimit(.minutes(5)))
    struct CLISignalTests {
        private final class Marker: NSObject {}

        private static var silenceExecutable: URL {
            Bundle(for: Marker.self).bundleURL.deletingLastPathComponent().appending(path: "silence")
        }

        private static func names(in directory: URL) throws -> [String] {
            try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        }

        private static func temporaryFiles(in directory: URL) -> [URL] {
            let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
            return names.filter { $0.hasPrefix(".") }.map { directory.appending(path: $0) }
        }

        /// Starts the command.
        ///
        /// - Parameters:
        ///   - arguments: The arguments of the command.
        ///   - extraEnvironment: Environment variables to add.
        ///   - directory: The directory whose changes `changes` reports.
        /// - Returns: The process, its output, and two streams that end when the process ends.
        ///   `changes` also has an element after each change of the directory.
        private static func startSilence(
            arguments: [String],
            extraEnvironment: [String: String] = [:],
            watching directory: URL
        ) throws -> (
            process: Process, output: Pipe, errors: Pipe, changes: AsyncStream<Void>, exit: AsyncStream<Void>
        ) {
            let process = Process()
            process.executableURL = silenceExecutable
            process.arguments = arguments
            if !extraEnvironment.isEmpty {
                var environment = ProcessInfo.processInfo.environment
                for (key, value) in extraEnvironment { environment[key] = value }
                process.environment = environment
            }
            let output = Pipe()
            let errors = Pipe()
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = output
            process.standardError = errors
            let (changes, change) = try changes(of: directory)
            let (exit, finish) = AsyncStream<Void>.makeStream()
            process.terminationHandler = { _ in
                change.finish()
                finish.finish()
            }
            try process.run()
            return (process, output, errors, changes, exit)
        }

        /// A stream with an element after each change of a file or a directory.
        ///
        /// The first element comes when the system watches the location,
        /// so a consumer that checks its condition for each element misses no change.
        private static func changes(
            of url: URL
        ) throws -> (stream: AsyncStream<Void>, continuation: AsyncStream<Void>.Continuation) {
            let descriptor = open(url.path, O_EVTONLY)
            guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            let source = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: descriptor,
                eventMask: [.write, .extend],
                queue: .global()
            )
            let (stream, continuation) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
            source.setRegistrationHandler { continuation.yield() }
            source.setEventHandler { continuation.yield() }
            source.setCancelHandler { close(descriptor) }
            continuation.onTermination = { _ in source.cancel() }
            source.activate()
            return (stream, continuation)
        }

        /// Waits until the command has created a file, and fails when the command ends first.
        private static func waitForFile(_ file: URL, of process: Process, _ changes: AsyncStream<Void>) async throws {
            for await _ in changes where FileManager.default.fileExists(atPath: file.path) { break }
            try Task.checkCancellation()
            try #require(process.isRunning)
        }

        private static func waitForExit(of process: Process, _ exit: AsyncStream<Void>) async throws {
            for await _ in exit {}
            // The time limit ends the wait too, and a process that runs has no termination status.
            try Task.checkCancellation()
        }

        #if DEBUG
            /// A signal delivered after signal registration and before the command handler attaches cancels even a
            /// fast `silence status` command before `command.execute()` is entered and without printing to stdout.
            @Test(arguments: [SIGINT, SIGTERM])
            func pendingSignalBeforeCommandStartsCancelsStatus(signal: Int32) async throws {
                let directory = try TestAudio.temporaryDirectory()
                defer { try? FileManager.default.removeItem(at: directory) }
                let readyFile = directory.appending(path: "ready")
                let enteredFile = directory.appending(path: "entered")

                let (process, output, errors, changes, exit) = try Self.startSilence(
                    arguments: ["status"],
                    extraEnvironment: [
                        "SILENCE_SIGNAL_READY_FILE": readyFile.path,
                        "SILENCE_COMMAND_ENTERED_FILE": enteredFile.path,
                    ],
                    watching: directory
                )
                defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

                try await Self.waitForFile(readyFile, of: process, changes)
                kill(process.processIdentifier, signal)
                try await Self.waitForExit(of: process, exit)

                #expect(process.terminationReason == .exit)
                #expect(process.terminationStatus == 130)
                let stderr = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                #expect(stderr == "Cancelled.\n")
                #expect(stdout.isEmpty)
                #expect(!FileManager.default.fileExists(atPath: enteredFile.path))
            }
        #endif

        #if DEBUG
            /// A signal after the temporary files are created and before any audio is read cancels cleanly:
            /// the command prints "Cancelled.", exits with status 130, removes the temporary files,
            /// and keeps both existing destinations.
            ///
            /// The command stops at that point until the signal, so the test does not depend on
            /// how long the isolation takes.
            @Test(arguments: [SIGINT, SIGTERM])
            func signalDuringStartupCancelsCleanly(signal: Int32) async throws {
                try await Self.expectCleanCancellation(
                    signal: signal,
                    holdVariable: "SILENCE_STAGED_HOLD_FILE",
                    atHold: { temporaryFiles in
                        // Both files are staged, and neither has more than its header.
                        #expect(temporaryFiles.count == 2)
                    }
                )
            }

            /// A signal after the first piece of audio is written cancels cleanly, with the same results.
            ///
            /// The command stops after that write until the signal, and more of the input remains.
            @Test(arguments: [SIGINT, SIGTERM])
            func signalWhileWritingCancelsCleanly(signal: Int32) async throws {
                try await Self.expectCleanCancellation(
                    signal: signal,
                    holdVariable: "SILENCE_WRITING_HOLD_FILE",
                    atHold: { temporaryFiles in
                        #expect(temporaryFiles.count == 2)
                        // The audio file buffers its writes, so the size on disk can trail the write.
                        let file = try #require(temporaryFiles.first)
                        let (changes, _) = try Self.changes(of: file)
                        for await _ in changes where Self.size(of: file) > 4_096 { break }
                        try Task.checkCancellation()
                    }
                )
            }

            /// Starts an isolation that stops at a point, sends a signal there, and checks the cancellation.
            ///
            /// - Parameters:
            ///   - signal: The signal to send.
            ///   - holdVariable: The environment variable that names the point where the command stops.
            ///   - atHold: Checks the temporary files while the command is stopped.
            private static func expectCleanCancellation(
                signal: Int32,
                holdVariable: String,
                atHold: ([URL]) async throws -> Void
            ) async throws {
                let directory = try TestAudio.temporaryDirectory()
                defer { try? FileManager.default.removeItem(at: directory) }
                // The marker has a directory of its own, so that the output directory holds only audio files.
                let markers = try TestAudio.temporaryDirectory()
                defer { try? FileManager.default.removeItem(at: markers) }
                let holdFile = markers.appending(path: "hold")
                let source = directory.appending(path: "source.caf")
                let voice = directory.appending(path: "voice.wav")
                let background = directory.appending(path: "background.wav")
                let existingVoice = Data("Existing voice file.".utf8)
                let existingBackground = Data("Existing background file.".utf8)
                try existingVoice.write(to: voice)
                try existingBackground.write(to: background)

                // Five seconds is several pieces of audio, so input remains after the first write.
                let channel = TestAudio.voice(seconds: 5, sampleRate: 48_000)
                try TestAudio.write([channel, channel, channel, channel], to: source)

                let (process, output, errors, changes, exit) = try startSilence(
                    arguments: [
                        "isolate", source.path, voice.path, "--background", background.path,
                        "--channel-policy", "perChannel",
                    ],
                    extraEnvironment: [holdVariable: holdFile.path],
                    watching: markers
                )
                defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

                // The command stays at the point for as long as the suite's time limit.
                try await waitForFile(holdFile, of: process, changes)
                try await atHold(temporaryFiles(in: directory))
                try #require(process.isRunning)
                kill(process.processIdentifier, signal)
                try await waitForExit(of: process, exit)

                #expect(process.terminationReason == .exit)
                #expect(process.terminationStatus == 130)
                let stderr = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                #expect(stderr == "Cancelled.\n")
                #expect(stdout.isEmpty)
                #expect(try names(in: directory) == ["background.wav", "source.caf", "voice.wav"])
                #expect(try Data(contentsOf: voice) == existingVoice)
                #expect(try Data(contentsOf: background) == existingBackground)
            }

            private static func size(of url: URL) -> Int {
                (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
            }
        #endif
    }
#endif
