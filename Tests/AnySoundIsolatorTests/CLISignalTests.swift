#if os(macOS)
    import Darwin
    import Foundation
    import Testing

    @testable import AnySoundIsolator

    /// Subprocess tests of `silence`'s signal handling and cleanup.
    @Suite(.enabled(if: SystemSoundIsolationModel().isAvailable), .timeLimit(.minutes(2)))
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

        private static func startSilence(
            arguments: [String],
            extraEnvironment: [String: String] = [:]
        ) throws -> (
            process: Process, output: Pipe, errors: Pipe, exit: AsyncStream<Void>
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
            let (exit, finish) = AsyncStream<Void>.makeStream()
            process.terminationHandler = { _ in finish.finish() }
            try process.run()
            return (process, output, errors, exit)
        }

        private static func waitForExit(of process: Process, _ exit: AsyncStream<Void>) async {
            let watchdog = Task {
                try? await Task.sleep(for: .seconds(30))
                if process.isRunning { kill(process.processIdentifier, SIGKILL) }
            }
            for await _ in exit {}
            watchdog.cancel()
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

                let (process, output, errors, exit) = try Self.startSilence(
                    arguments: ["status"],
                    extraEnvironment: [
                        "SILENCE_SIGNAL_READY_FILE": readyFile.path,
                        "SILENCE_COMMAND_ENTERED_FILE": enteredFile.path,
                    ]
                )
                defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

                try await waitUntil("signal handlers are registered", limit: .seconds(25)) {
                    FileManager.default.fileExists(atPath: readyFile.path) || !process.isRunning
                }
                try #require(process.isRunning)
                kill(process.processIdentifier, signal)
                await Self.waitForExit(of: process, exit)

                #expect(process.terminationReason == .exit)
                #expect(process.terminationStatus == 130)
                let stderr = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
                #expect(stderr == "Cancelled.\n")
                #expect(stdout.isEmpty)
                #expect(!FileManager.default.fileExists(atPath: enteredFile.path))
            }
        #endif

        /// Sending SIGINT or SIGTERM as soon as staging starts cancels cleanly, prints "Cancelled.",
        /// exits with status 130, removes temporary files, and preserves both existing destinations.
        @Test(arguments: [SIGINT, SIGTERM])
        func signalDuringStartupCancelsCleanly(signal: Int32) async throws {
            let directory = try TestAudio.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let source = directory.appending(path: "source.caf")
            let voice = directory.appending(path: "voice.wav")
            let background = directory.appending(path: "background.wav")
            let existingVoice = Data("Existing voice file.".utf8)
            let existingBackground = Data("Existing background file.".utf8)
            try existingVoice.write(to: voice)
            try existingBackground.write(to: background)

            // 4 channels with perChannel gives plenty of startup and processing time before completion.
            let channel = TestAudio.voice(seconds: 20, sampleRate: 48_000)
            try TestAudio.write([channel, channel, channel, channel], to: source)

            let (process, output, errors, exit) = try Self.startSilence(arguments: [
                "isolate", source.path, voice.path, "--background", background.path, "--channel-policy", "perChannel",
            ])
            defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

            // Wait until the first temporary file appears (right after signal handlers are installed and staging starts).
            try await waitUntil("temporary files are staged", limit: .seconds(20)) {
                !Self.temporaryFiles(in: directory).isEmpty || !process.isRunning
            }
            try #require(process.isRunning)
            kill(process.processIdentifier, signal)
            await Self.waitForExit(of: process, exit)

            #expect(process.terminationReason == .exit)
            #expect(process.terminationStatus == 130)
            let stderr = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            #expect(stderr == "Cancelled.\n")
            #expect(stdout.isEmpty)
            #expect(try Self.names(in: directory) == ["background.wav", "source.caf", "voice.wav"])
            #expect(try Data(contentsOf: voice) == existingVoice)
            #expect(try Data(contentsOf: background) == existingBackground)
        }

        /// Sending SIGINT or SIGTERM while `silence` is actively writing blocks cancels cleanly,
        /// exits with status 130, removes temporary files, and preserves both existing destinations.
        @Test(arguments: [SIGINT, SIGTERM])
        func signalWhileWritingCancelsCleanly(signal: Int32) async throws {
            let directory = try TestAudio.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let source = directory.appending(path: "source.caf")
            let voice = directory.appending(path: "voice.wav")
            let background = directory.appending(path: "background.wav")
            let existingVoice = Data("Existing voice file.".utf8)
            let existingBackground = Data("Existing background file.".utf8)
            try existingVoice.write(to: voice)
            try existingBackground.write(to: background)

            let channel = TestAudio.voice(seconds: 25, sampleRate: 48_000)
            try TestAudio.write([channel, channel, channel, channel], to: source)

            let (process, output, errors, exit) = try Self.startSilence(arguments: [
                "isolate", source.path, voice.path, "--background", background.path, "--channel-policy", "perChannel",
            ])
            defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

            // Wait until at least one staged file has audio blocks written to it.
            try await waitUntil("temporary files receive audio data", limit: .seconds(20)) {
                let temps = Self.temporaryFiles(in: directory)
                let hasData = temps.contains { url in
                    let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
                    return size > 4_096
                }
                return hasData || !process.isRunning
            }
            try #require(process.isRunning)
            kill(process.processIdentifier, signal)
            await Self.waitForExit(of: process, exit)

            #expect(process.terminationReason == .exit)
            #expect(process.terminationStatus == 130)
            let stderr = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            let stdout = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            #expect(stderr == "Cancelled.\n")
            #expect(stdout.isEmpty)
            #expect(try Self.names(in: directory) == ["background.wav", "source.caf", "voice.wav"])
            #expect(try Data(contentsOf: voice) == existingVoice)
            #expect(try Data(contentsOf: background) == existingBackground)
        }
    }
#endif
