import ArgumentParser
import Darwin
import Foundation
import Synchronization

@main
struct Silence: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "silence",
        abstract: "Isolate a sound, such as a voice, in a local audio file.",
        discussion: "SIGINT and SIGTERM cancel the operation and remove unfinished output files.",
        subcommands: [Isolate.self, Prepare.self, Status.self],
        defaultSubcommand: Isolate.self
    )
}

/// A subcommand whose operation SIGINT and SIGTERM cancel.
///
/// Cancellation prints "Cancelled." and exits with status 130;
/// other errors print `error: <description>` and exit with status 1.
protocol CancellableCommand: AsyncParsableCommand, Sendable {
    func execute() async throws
}

extension CancellableCommand {
    mutating func run() async throws {
        let command = self
        // Install and register signal handlers before starting work so early signals are not lost.
        let signals = await SignalHandlers.install(for: [SIGINT, SIGTERM])
        defer { signals.remove() }
        // Gate execution until `onSignal` has attached and delivered any signal that arrived during install.
        let (gateStream, gate) = AsyncStream<Void>.makeStream()
        let operation = Task {
            for await _ in gateStream {}
            try Task.checkCancellation()
            #if DEBUG
                if let enteredPath = ProcessInfo.processInfo.environment["SILENCE_COMMAND_ENTERED_FILE"] {
                    FileManager.default.createFile(atPath: enteredPath, contents: nil)
                }
            #endif
            try await command.execute()
        }
        #if DEBUG
            if let readyPath = ProcessInfo.processInfo.environment["SILENCE_SIGNAL_READY_FILE"] {
                FileManager.default.createFile(atPath: readyPath, contents: nil)
                // The test sends the signal after it sees the file.
                // In a full test run, the test's task can wait about 30 seconds for a thread,
                // so the wait here is as long as the time limit of the test suite.
                let deadline = ContinuousClock.now + .seconds(120)
                while !signals.hasSignalled && ContinuousClock.now < deadline {
                    try? await Task.sleep(for: .milliseconds(5))
                }
            }
        #endif
        signals.onSignal { operation.cancel() }
        gate.finish()
        do {
            try await operation.value
        } catch is CancellationError {
            FileHandle.standardError.write(Data("Cancelled.\n".utf8))
            throw ExitCode(130)
        } catch {
            FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
            throw ExitCode.failure
        }
    }
}

/// Dispatch sources that run one handler when the process gets a signal.
final class SignalHandlers: Sendable {
    private struct State {
        var isSignalled = false
        var handler: (@Sendable () -> Void)?
        // A Dispatch source is safe to cancel from any thread.
        nonisolated(unsafe) var sources: [any DispatchSourceSignal] = []
    }

    private let state = Mutex(State())

    /// Ignores the default action of signals and watches for them.
    ///
    /// The method returns after the system has registered every source.
    /// A signal after that point is not lost and does not end the process.
    static func install(for numbers: [Int32]) async -> SignalHandlers {
        let handlers = SignalHandlers()
        for number in numbers {
            signal(number, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: number, queue: .global())
            source.setEventHandler { handlers.signalled() }
            await withCheckedContinuation { continuation in
                source.setRegistrationHandler { continuation.resume() }
                source.activate()
            }
            handlers.state.withLock { $0.sources.append(source) }
        }
        return handlers
    }

    /// Whether at least one watched signal has arrived.
    var hasSignalled: Bool {
        state.withLock(\.isSignalled)
    }

    /// Sets what runs at a signal. It runs at once when a signal has arrived already.
    func onSignal(_ handler: @escaping @Sendable () -> Void) {
        let isSignalled = state.withLock { state in
            state.handler = handler
            return state.isSignalled
        }
        if isSignalled { handler() }
    }

    /// Stops watching for the signals.
    func remove() {
        let sources = state.withLock { state in
            defer { state.sources = [] }
            return state.sources
        }
        for source in sources { source.cancel() }
    }

    private func signalled() {
        let handler = state.withLock { state in
            state.isSignalled = true
            return state.handler
        }
        handler?()
    }
}
