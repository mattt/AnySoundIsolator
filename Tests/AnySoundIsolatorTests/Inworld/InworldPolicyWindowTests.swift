#if MLX
    import AVFoundation
    import Foundation
    import Testing

    @testable import AnySoundIsolator

    extension InworldParityTests {
        /// The executor applies the policy to the windows that it renders before the input ends.
        ///
        /// For a clip of 11 seconds, `process` renders the first window and returns its first 6 seconds.
        /// `finish` renders the last window, so the output of a whole clip can hide a missing policy here.
        @Test func processAppliesThePolicyToTheFirstWindow() async throws {
            let model = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
            _ = try await Self.isolator(model)
            let input = try await TestAudio.read(Self.fixtures.appending(path: "v1.5_foreground_11s/input.wav"))[0]
            let executor = try await model.makeExecutor(
                for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
            )
            let processed = try await executor.process(try AudioSamples(channels: [input])).channels[0]

            let runtime = try await InworldRuntime.shared(contentsOf: model.file)
            #expect(input.count > runtime.chunk)
            #expect(processed.count == runtime.chunk - runtime.overlap)
            let window = Array(input.prefix(runtime.chunk))
            let both = Array(try await runtime.render(window, policy: .both).prefix(processed.count))
            let foreground = Array(try await runtime.render(window, policy: .foreground).prefix(processed.count))
            #expect(TestAudio.maximumDifference(processed, both) <= 1e-6)
            #expect(TestAudio.maximumDifference(processed, foreground) > Self.tolerance)
        }
    }
#endif
