#if os(macOS)
    import Foundation
    import Testing

    /// Subprocess tests of how `silence` reads its path arguments.
    @Suite(.timeLimit(.minutes(5))) struct CLIPathTests {
        private final class Marker: NSObject {}

        /// A `..` after a link to a directory is the parent of the directory that the link names.
        ///
        /// Each case gives `other/x.wav` once by that path and once by a path through the link.
        /// The command refuses one file in two places before it opens any,
        /// so the refusal shows that both paths name the same file, and the test needs no audio engine.
        /// `x.wav` beside the link is the file that the path names when `..` is removed as text.
        @Test(arguments: [
            ["sub/../x.wav", "other/x.wav"],
            ["other/x.wav", "sub/../x.wav"],
            ["other/x.wav", "voice.wav", "--background", "sub/../x.wav"],
            ["./other/x.wav", "./sub/../x.wav"],
        ])
        func parentOfALinkedDirectoryIsResolved(paths: [String]) async throws {
            let directory = try TestAudio.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            try FileManager.default.createDirectory(
                at: directory.appending(path: "other/deep"),
                withIntermediateDirectories: true
            )
            try FileManager.default.createSymbolicLink(
                atPath: directory.appending(path: "sub").path,
                withDestinationPath: "other/deep"
            )
            let unrelated = Data("Keep me.".utf8)
            try unrelated.write(to: directory.appending(path: "x.wav"))
            try TestAudio.write([TestAudio.voice(seconds: 0.1)], to: directory.appending(path: "other/x.wav"))

            let process = Process()
            process.executableURL = Bundle(for: Marker.self).bundleURL
                .deletingLastPathComponent().appending(path: "silence")
            process.arguments = ["isolate"] + paths
            process.currentDirectoryURL = directory
            let errors = Pipe()
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = FileHandle.nullDevice
            process.standardError = errors
            let (exit, finish) = AsyncStream<Void>.makeStream()
            process.terminationHandler = { _ in finish.finish() }
            try process.run()
            defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }
            for await _ in exit {}
            // The time limit ends the wait too, and a process that runs has no termination status.
            try Task.checkCancellation()

            let message = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            #expect(process.terminationStatus == 1)
            #expect(message.contains("must be different files"))
            #expect(try Data(contentsOf: directory.appending(path: "x.wav")) == unrelated)
        }
    }
#endif
