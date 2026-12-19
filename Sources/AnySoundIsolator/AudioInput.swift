import AVFoundation

/// A piece of input for a stream: a copy of an audio buffer that can cross concurrency domains.
///
/// `AVAudioPCMBuffer` is not `Sendable`, and audio capture reuses its buffers,
/// so a capture callback cannot give a buffer to an `AsyncStream`.
/// Wrap the buffer first. The initializer copies the samples,
/// so the input does not change when the capture buffer does:
///
/// ```swift
/// let (buffers, input) = AsyncStream<AudioInput>.makeStream()
/// engine.inputNode.installTap(onBus: 0, bufferSize: 4_096, format: nil) { @Sendable buffer, _ in
///     input.yield(AudioInput(buffer: buffer))
/// }
/// ```
///
/// Mark the closure `@Sendable`. The audio system can call it on a thread that is not the main thread,
/// and a closure that takes the main actor from its context stops the program there.
///
/// The type has the role of `AnalyzerInput` in the Speech framework.
public struct AudioInput: @unchecked Sendable {
    /// The package's private immutable copy of the audio.
    let storage: AVAudioPCMBuffer

    /// An independent copy of the audio buffer.
    ///
    /// Each access returns a new buffer, so changes to it do not affect this value or other tasks.
    public var buffer: AVAudioPCMBuffer {
        PCM.copy(of: storage)
    }

    /// Creates an input with a copy of a buffer's audio.
    ///
    /// - Parameter buffer: Audio in any PCM format. You can reuse the buffer afterward.
    public init(buffer: AVAudioPCMBuffer) {
        self.storage = PCM.copy(of: buffer)
    }

    /// Wraps a buffer that the package made and that nothing else holds.
    init(owning buffer: AVAudioPCMBuffer) {
        self.storage = buffer
    }
}
