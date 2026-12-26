import AnySoundIsolator
import ArgumentParser
import Foundation
import Synchronization

struct Isolate: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Isolate the voice in one local file and write it to another.",
        discussion: """
            The output has the input's sample rate, channel count, and length. \
            Its extension selects its type: wav and caf are exact, and m4a is AAC.
            """
    )

    @Argument(help: "A local audio file.")
    var input: String

    @Argument(help: "Where to write the isolated voice (wav, caf, or m4a).")
    var output: String

    @Option(
        help: ArgumentHelp(
            "Also write the sound that was removed, which is the input minus the voice.",
            valueName: "path"
        )
    )
    var background: String?

    @Option(
        help: "What to do when the input has more channels than the model takes."
    )
    var channelPolicy: IsolationOptions.ChannelPolicy = .downmix

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        let progress = Progress()
        let clock = ContinuousClock()
        let started = clock.now
        #if DEBUG
            try await model.isolator().isolate(
                contentsOf: fileURL(input),
                to: fileURL(output),
                background: background.map(fileURL),
                options: IsolationOptions(channelPolicy: channelPolicy),
                progress: progress,
                afterStaging: DebugHold.hook(named: "SILENCE_STAGED_HOLD_FILE"),
                afterWrite: DebugHold.hook(named: "SILENCE_WRITING_HOLD_FILE")
            )
        #else
            try await model.isolator().isolate(
                contentsOf: fileURL(input),
                to: fileURL(output),
                background: background.map(fileURL),
                options: IsolationOptions(channelPolicy: channelPolicy),
                progress: progress
            )
        #endif
        let elapsed = clock.now - started
        let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18
        let message = String(format: "Isolated %lld frames in %.2f s.\n", progress.completedUnitCount, seconds)
        FileHandle.standardError.write(Data(message.utf8))
    }
}

/// The location that a path argument names, with the links in its directory resolved.
///
/// `URL(fileURLWithPath:)` removes a `..` from a relative path as text.
/// After a link to a directory, the result can name another file than the file system does.
private func fileURL(_ path: String) -> URL {
    let absolute = path.hasPrefix("/") ? path : "\(FileManager.default.currentDirectoryPath)/\(path)"
    let url = URL(fileURLWithPath: absolute)
    return url.deletingLastPathComponent().resolvingSymlinksInPath().appending(path: url.lastPathComponent)
}

#if DEBUG
    /// A point where the command stops for a test, in debug builds only.
    ///
    /// A test that sends a signal at a point in the work cannot rely on how long the work takes:
    /// on a busy machine, the command can finish before the test's task runs.
    /// The test names a file in an environment variable. At the point, the command creates the file
    /// and then waits until its task is cancelled, which the signal does.
    enum DebugHold {
        /// Returns a hook for the point that an environment variable names, or `nil` when the variable is not set.
        ///
        /// The hook acts the first time that it runs. It must run in the command's task.
        /// The wait ends without cancellation after 120 seconds, the time limit of the test suite.
        static func hook(named variable: String) -> (@Sendable () -> Void)? {
            guard let path = ProcessInfo.processInfo.environment[variable] else { return nil }
            let hasRun = Mutex(false)
            return {
                let isFirst = hasRun.withLock { hasRun in
                    defer { hasRun = true }
                    return !hasRun
                }
                guard isFirst else { return }
                FileManager.default.createFile(atPath: path, contents: nil)
                let deadline = ContinuousClock.now + .seconds(120)
                while !Task.isCancelled && ContinuousClock.now < deadline { usleep(5_000) }
            }
        }
    }
#endif
