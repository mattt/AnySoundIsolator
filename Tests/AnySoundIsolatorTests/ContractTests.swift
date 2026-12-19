import AVFoundation
import CoreMedia
import Foundation
import Synchronization
import Testing

@testable import AnySoundIsolator

/// Tests of what the isolator promises for every engine, with a stand-in engine
/// that returns half of its input.
@Suite struct ContractTests {
    let input = TestAudio.voice(seconds: 1.5)

    /// The latency of the stand-in engine and the size of the blocks that it returns.
    static let engines = [(latency: 0, blockSize: 1), (0, 1_000), (777, 1), (777, 1_000)]

    @Test(arguments: engines, [100, 4_800, 100_000])
    func outputMatchesInputFrameForFrame(engine: (latency: Int, blockSize: Int), bufferSize: Int) async throws {
        let isolator = SoundIsolator(model: StandInModel(latency: engine.latency, blockSize: engine.blockSize))
        let buffers = try TestAudio.buffers([input], size: bufferSize)
        let result = try await TestAudio.collect(isolator.streamIsolation(of: Buffers(buffers)))

        // The latency is gone, and no frame is missing or extra.
        #expect(result.isolated == [input.map { $0 * 0.5 }])
        #expect(result.source == [input])
    }

    @Test(arguments: [-300, 300])
    func outputHasTheInputLengthWhenTheEngineDoesNot(extraFrames: Int) async throws {
        let isolator = SoundIsolator(model: StandInModel(latency: 123, extraFrames: extraFrames))
        let audio = try await isolator.isolate(try TestAudio.buffer([input]))
        let isolated = TestAudio.channels(audio.buffer)[0]

        #expect(isolated.count == input.count)
        let kept = input.count - max(0, -extraFrames)
        #expect(Array(isolated[..<kept]) == input[..<kept].map { $0 * 0.5 })
        #expect(isolated[kept...].allSatisfy { $0 == 0 })
    }

    @Test(arguments: [16_000.0, 44_100.0, 96_000.0])
    func engineAtAnotherSampleRateStaysOnTheTimeline(sampleRate: Double) async throws {
        let input = TestAudio.voice(seconds: 2, sampleRate: sampleRate)
        let isolator = SoundIsolator(
            model: StandInModel(sampleRate: 48_000, gain: 1, latency: 480, blockSize: 4_096)
        )
        let buffers = try TestAudio.buffers([input], size: 4_000, sampleRate: sampleRate)
        let result = try await TestAudio.collect(isolator.streamIsolation(of: Buffers(buffers)))
        let isolated = result.isolated[0]

        #expect(isolated.count == input.count)
        #expect(Alignment.lag(of: isolated, behind: input, maximumLag: 500) == 0)
        // The test signal has nothing above 4 kHz, so it survives two sample rate conversions.
        let middle = 2_000 ..< input.count - 2_000
        let difference = zip(isolated[middle], input[middle]).map { $0 - $1 }
        #expect(TestAudio.level(difference) < 0.05 * TestAudio.level(Array(input[middle])))
    }

    @Test func oneChannelEngineProcessesEachChannelWhenAsked() async throws {
        let channels = (1 ... 3).map { TestAudio.voice(seconds: 0.5, seed: UInt64($0)) }
        let executors = Counter()
        let isolator = SoundIsolator(model: StandInModel(latency: 50, executors: executors))
        let audio = try await isolator.isolate(
            try TestAudio.buffer(channels),
            options: IsolationOptions(channelPolicy: .perChannel)
        )

        #expect(audio.buffer.format.channelCount == 3)
        #expect(TestAudio.channels(audio.buffer) == channels.map { channel in channel.map { $0 * 0.5 } })
        #expect(await executors.value == 3)
    }

    @Test(arguments: [2, 3])
    func oneChannelEngineGetsADownmixByDefault(channelCount: Int) async throws {
        let channels = (1 ... channelCount).map { TestAudio.voice(seconds: 0.5, seed: UInt64($0)) }
        let executors = Counter()
        let isolator = SoundIsolator(model: StandInModel(gain: 0.5, latency: 50, blockSize: 700, executors: executors))
        #expect(IsolationOptions().channelPolicy == .downmix)
        let result = try await TestAudio.collect(
            isolator.streamIsolation(of: Buffers(try TestAudio.buffers(channels, size: 1_000)))
        )

        // The engine ran once, on the average of the channels.
        #expect(await executors.value == 1)
        let scale = 1.0 / Double(channelCount)
        let average = channels[0].indices.map { index in
            Float(channels.reduce(0.0) { $0 + Double($1[index]) } * scale)
        }
        // The output has the input's channels, each with the one result, and the source is unchanged.
        #expect(result.isolated == Array(repeating: average.map { $0 * 0.5 }, count: channelCount))
        #expect(result.source == channels)
    }

    @Test func backgroundAfterADownmixKeepsEachChannel() async throws {
        let channels = (1 ... 2).map { TestAudio.voice(seconds: 0.5, seed: UInt64($0)) }
        let audio = try await SoundIsolator(model: StandInModel(gain: 1)).isolate(try TestAudio.buffer(channels))
        let isolated = TestAudio.channels(audio.buffer)
        let background = TestAudio.channels(audio.background())
        let restored = TestAudio.channels(try audio.mixed(backgroundLevel: 1))

        #expect(isolated[0] == isolated[1])
        for channel in 0 ..< 2 {
            // In each channel, the isolated sound and the background add up to the source.
            let sum = zip(isolated[channel], background[channel]).map { $0 + $1 }
            #expect(TestAudio.maximumDifference(sum, channels[channel]) < 1e-6)
            #expect(TestAudio.maximumDifference(restored[channel], channels[channel]) < 1e-6)
        }
        // An engine that returns its input removes nothing from the average,
        // so the background is what differs between the channels: half of left minus right.
        let side = zip(channels[0], channels[1]).map { ($0 - $1) / 2 }
        #expect(TestAudio.maximumDifference(background[0], side) < 1e-6)
        #expect(TestAudio.maximumDifference(background[1], side.map { -$0 }) < 1e-6)
    }

    @Test func downmixAtAnotherSampleRateStaysOnTheTimeline() async throws {
        let channels = (1 ... 2).map { TestAudio.voice(seconds: 2, sampleRate: 16_000, seed: UInt64($0)) }
        let isolator = SoundIsolator(model: StandInModel(sampleRate: 48_000, gain: 1, latency: 480))
        let audio = try await isolator.isolate(try TestAudio.buffer(channels, sampleRate: 16_000))
        let isolated = TestAudio.channels(audio.buffer)
        let average = zip(channels[0], channels[1]).map { ($0 + $1) / 2 }

        #expect(isolated[0].count == average.count)
        #expect(isolated[0] == isolated[1])
        #expect(Alignment.lag(of: isolated[0], behind: average, maximumLag: 500) == 0)
    }

    @Test func engineThatTakesEveryChannelGetsOneExecutor() async throws {
        let channels = (1 ... 2).map { TestAudio.voice(seconds: 0.5, seed: UInt64($0)) }
        // The channel policy does not apply to an engine that takes all of the channels.
        for policy in [IsolationOptions.ChannelPolicy.downmix, .perChannel] {
            let executors = Counter()
            let isolator = SoundIsolator(model: StandInModel(channelCount: nil, executors: executors))
            let audio = try await isolator.isolate(
                try TestAudio.buffer(channels),
                options: IsolationOptions(channelPolicy: policy)
            )

            #expect(TestAudio.channels(audio.buffer) == channels.map { channel in channel.map { $0 * 0.5 } })
            #expect(await executors.value == 1)
        }
    }

    @Test func backgroundAndMixComeFromTheSource() async throws {
        let isolator = SoundIsolator(model: StandInModel(gain: 0.25, latency: 10))
        let audio = try await isolator.isolate(try TestAudio.buffer([input]))
        let isolated = TestAudio.channels(audio.buffer)[0]
        let background = TestAudio.channels(audio.background())[0]

        // The isolated sound and the background add up to the input.
        let sum = zip(isolated, background).map { $0 + $1 }
        #expect(TestAudio.maximumDifference(sum, input) < 1e-6)
        #expect(TestAudio.maximumDifference(background, input.map { $0 * 0.75 }) < 1e-6)

        #expect(TestAudio.channels(try audio.mixed(backgroundLevel: 0))[0] == isolated)
        #expect(TestAudio.maximumDifference(TestAudio.channels(try audio.mixed(backgroundLevel: 1))[0], input) < 1e-6)
        let half = TestAudio.channels(try audio.mixed(backgroundLevel: 0.5))[0]
        #expect(TestAudio.maximumDifference(half, input.map { $0 * 0.625 }) < 1e-6)

        #expect(audio.framePosition == 0)
        #expect(audio.timeRange.duration.seconds == 1.5)
    }

    @Test func sixteenBitInterleavedInputIsConverted() async throws {
        let format = try #require(
            AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 2, interleaved: true)
        )
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4))
        buffer.frameLength = 4
        let samples = try #require(buffer.int16ChannelData)[0]
        for (index, value) in [16_384, -16_384, 8_192, -8_192, 0, 0, 32_767, -32_768].enumerated() {
            samples[index] = Int16(value)
        }
        let audio = try await SoundIsolator(model: StandInModel(channelCount: nil, gain: 1)).isolate(buffer)

        #expect(audio.buffer.format.sampleRate == 16_000)
        #expect(audio.buffer.format.commonFormat == .pcmFormatFloat32)
        let channels = TestAudio.channels(audio.buffer)
        #expect(TestAudio.maximumDifference(channels[0], [0.5, 0.25, 0, 1]) < 1e-4)
        #expect(TestAudio.maximumDifference(channels[1], [-0.5, -0.25, 0, -1]) < 1e-4)
    }

    @Test func inputCopiesABufferThatTheCallerReuses() async throws {
        let shared = try TestAudio.buffer([Array(repeating: 0, count: 100)])
        let data = try #require(shared.floatChannelData)[0]
        var block = 0
        let source = Buffers {
            guard block < 5 else { return nil }
            block += 1
            for index in 0 ..< 100 { data[index] = Float(block) }
            return shared
        }
        let isolator = SoundIsolator(model: StandInModel(gain: 1, latency: 30, blockSize: 250))
        let result = try await TestAudio.collect(isolator.streamIsolation(of: source))

        #expect(result.isolated[0] == (1 ... 5).flatMap { Array(repeating: Float($0), count: 100) })
    }

    /// A change to the caller's buffer after it is wrapped, and before the stream reads the input,
    /// does not reach the stream.
    @Test func inputKeepsItsAudioWhenTheBufferChangesLater() async throws {
        let original = TestAudio.voice(seconds: 0.1)
        let shared = try TestAudio.buffer([original])
        let input = AudioInput(buffer: shared)
        let data = try #require(shared.floatChannelData)[0]
        for index in 0 ..< Int(shared.frameLength) { data[index] = 9 }
        shared.frameLength = 1

        #expect(TestAudio.channels(input.buffer) == [original])
        let (stream, continuation) = AsyncStream<AudioInput>.makeStream()
        continuation.yield(input)
        continuation.finish()
        let isolator = SoundIsolator(model: StandInModel(gain: 1))
        let result = try await TestAudio.collect(isolator.streamIsolation(of: stream))
        #expect(result.isolated == [original])
        #expect(result.source == [original])
    }

    /// A result that a caller makes holds copies, so the caller can reuse its buffers.
    @Test func resultCopiesTheBuffersOfItsInitializer() async throws {
        let isolated: [Float] = [0.5, 0.25, -0.5]
        let original: [Float] = [1, 0.5, -1]
        let buffer = try TestAudio.buffer([isolated])
        let source = try TestAudio.buffer([original])
        let audio = IsolatedAudio(buffer: buffer, source: source, framePosition: 7)
        for changed in [buffer, source] {
            let data = try #require(changed.floatChannelData)[0]
            for index in 0 ..< 3 { data[index] = 9 }
        }

        #expect(audio.buffer !== buffer)
        #expect(audio.source !== source)
        #expect(TestAudio.channels(audio.buffer) == [isolated])
        #expect(TestAudio.channels(audio.source) == [original])
        #expect(TestAudio.channels(audio.background()) == [[0.5, 0.25, -0.5]])
        #expect(audio.framePosition == 7)
    }

    /// Modifying buffers obtained from `AudioInput` or `IsolatedAudio` does not change the wrappers
    /// or race with concurrent reads across tasks.
    @Test func mutatingObtainedBuffersDoesNotAffectWrappersOrConcurrentReads() async throws {
        let original = TestAudio.voice(seconds: 0.1)
        let input = AudioInput(buffer: try TestAudio.buffer([original]))
        let obtainedInput = input.buffer
        let inputData = try #require(obtainedInput.floatChannelData)[0]
        for index in 0 ..< Int(obtainedInput.frameLength) { inputData[index] = 7 }
        obtainedInput.frameLength = 1
        #expect(TestAudio.channels(input.buffer) == [original])

        let isolator = SoundIsolator(model: StandInModel(gain: 0.5))
        let audio = try await isolator.isolate(try TestAudio.buffer([original]))
        let expectedIsolated = original.map { $0 * 0.5 }
        let expectedBackground = zip(original, expectedIsolated).map { $0 - $1 }

        // Mutate buffers obtained from `IsolatedAudio` and confirm private storage is unchanged.
        let obtainedIsolated = audio.buffer
        let obtainedSource = audio.source
        for mutated in [obtainedIsolated, obtainedSource] {
            let data = try #require(mutated.floatChannelData)[0]
            for index in 0 ..< Int(mutated.frameLength) { data[index] = -9 }
            mutated.frameLength = 0
        }
        #expect(TestAudio.channels(audio.buffer) == [expectedIsolated])
        #expect(TestAudio.channels(audio.source) == [original])
        #expect(TestAudio.maximumDifference(TestAudio.channels(audio.background())[0], expectedBackground) < 1e-6)

        // Concurrent mutation of obtained buffers alongside `background()` and `mixed(backgroundLevel:)`.
        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                for _ in 0 ..< 50 {
                    let copy = audio.source
                    if let data = copy.floatChannelData?[0] {
                        for index in 0 ..< Int(copy.frameLength) { data[index] = 42 }
                    }
                    copy.frameLength = 1
                }
            }
            group.addTask {
                for _ in 0 ..< 50 {
                    let background = TestAudio.channels(audio.background())[0]
                    #expect(TestAudio.maximumDifference(background, expectedBackground) < 1e-6)
                    let mixed = TestAudio.channels(try audio.mixed(backgroundLevel: 1))[0]
                    #expect(TestAudio.maximumDifference(mixed, original) < 1e-6)
                }
            }
            try await group.waitForAll()
        }
    }

    @Test func emptyInputGivesNoOutput() async throws {
        let isolator = SoundIsolator(model: StandInModel())
        let result = try await TestAudio.collect(isolator.streamIsolation(of: Buffers([])))
        #expect(result.pieces == 0)

        let audio = try await isolator.isolate(try TestAudio.buffer([[]]))
        #expect(audio.buffer.frameLength == 0)
    }

    @Test func unsupportedSoundIsAnError() async throws {
        let isolator = SoundIsolator(model: StandInModel(), isolating: .init(rawValue: "music"))
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([input]))
        } throws: { error in
            guard let error = error as? SoundIsolationError else { return false }
            return error.kind == .unsupportedSound && error.context.debugDescription.contains("music")
        }

        // An empty buffer or empty stream still rejects an unsupported sound before work.
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([[]]))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }

        let iteratorCreations = Mutex(0)
        let sourceReads = Mutex(0)
        let emptySource = ObservedSource(
            onMakeIterator: { iteratorCreations.withLock { $0 += 1 } },
            onNext: {
                sourceReads.withLock { $0 += 1 }
                return nil
            }
        )
        await #expect {
            _ = try await TestAudio.collect(isolator.streamIsolation(of: emptySource))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
        #expect(iteratorCreations.withLock { $0 } == 0)
        #expect(sourceReads.withLock { $0 } == 0)

        // An idle stream rejects the sound immediately instead of waiting for input (bounded to fail promptly).
        let (idleStream, continuation) = AsyncStream<AudioInput>.makeStream()
        defer { continuation.finish() }
        let idleReads = Mutex(0)
        let countedIdle = CountedSource(base: idleStream) { idleReads.withLock { $0 += 1 } }
        enum IdleOutcome {
            case timedOut
            case rejected(SoundIsolationError.Kind)
            case unexpected(String)
        }
        let outcome = await withTaskGroup(of: IdleOutcome.self) { group in
            group.addTask {
                do {
                    _ = try await TestAudio.collect(isolator.streamIsolation(of: countedIdle))
                    return .unexpected("stream succeeded")
                } catch let error as SoundIsolationError {
                    return .rejected(error.kind)
                } catch {
                    return .unexpected("\(error)")
                }
            }
            group.addTask {
                try? await Task.sleep(for: .seconds(2))
                return .timedOut
            }
            let first = await group.next() ?? .timedOut
            group.cancelAll()
            return first
        }
        guard case .rejected(.unsupportedSound) = outcome else {
            Issue.record("Expected prompt unsupportedSound rejection on idle stream; got \(outcome).")
            return
        }
        #expect(idleReads.withLock { $0 } == 0)

        // Preparation also rejects an unsupported sound before offering a download.
        await #expect {
            _ = try await isolator.assetInstallationRequest()
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
    }

    @Test func capabilitiesDescribeModelsAndWritableTypes() {
        #expect(SoundIsolator.writableFileExtensions == ["wav", "caf", "m4a"])
        let system = SystemSoundIsolationModel().capabilities
        #expect(system.sounds == [.voice])
        #expect(system.nativeSampleRates.requiresRuntimeProbe)
        #expect(system.nativeSampleRates.fixedSampleRate == nil)
        #expect(system.nativeSampleRates.supportsNatively(48_000) == nil)
        #expect(system.nativeSampleRates.supportsNatively(-1) == false)
        #expect(system.nativeSampleRates.supportsNatively(16_777_217) == false)
        #expect(!system.resamplesOtherSampleRates)
        #expect(system.nativeChannels.supportsNatively(1) == true)
        #expect(system.nativeChannels.supportsNatively(2) == true)
        #expect(system.nativeChannels.supportsNatively(3) == false)
        #expect(system.nativeChannels.supportsNatively(0) == false)
        #expect(system.supportsChannelPolicy)
        #expect(SoundIsolator().capabilities == system)

        // Default undeclared capabilities do not claim native support for arbitrary formats.
        let defaults = SoundIsolationCapabilities()
        #expect(defaults.nativeSampleRates.requiresRuntimeProbe)
        #expect(defaults.nativeChannels.requiresRuntimeProbe)
        #expect(defaults.nativeSampleRates.supportsNatively(48_000) == nil)
        #expect(defaults.nativeChannels.supportsNatively(2) == nil)
        #expect(SoundIsolationCapabilities.ChannelSupport.any.supportsNatively(65_535) == true)
        #expect(SoundIsolationCapabilities.ChannelSupport.any.supportsNatively(65_536) == false)
        #expect(SoundIsolationCapabilities.SampleRateSupport.set([16_000, 48_000]).supportsNatively(48_000) == true)
        #expect(SoundIsolationCapabilities.SampleRateSupport.set([16_000, 48_000]).supportsNatively(44_100) == false)
        #expect(
            SoundIsolationCapabilities.SampleRateSupport.range(8_000 ... 48_000).supportsNatively(24_000) == true
        )
        #expect(
            SoundIsolationCapabilities.SampleRateSupport.range(8_000 ... 48_000).supportsNatively(96_000) == false
        )
    }

    /// Capabilities are enforced before creating executors, while inapplicable tuning options are ignored.
    @Test func capabilitiesAreEnforcedBeforeCreatingExecutors() async throws {
        // Mono model declaring `.set([48_000])` with both conversions disabled.
        let strictMonoCaps = SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .set([48_000]),
            nativeChannels: .exact(1),
            resamplesOtherSampleRates: false,
            supportsChannelPolicy: false
        )
        let strictExecutors = Counter()
        let strictModel = StandInModel(
            sampleRate: 48_000,
            channelCount: 1,
            customCapabilities: strictMonoCaps,
            executors: strictExecutors
        )
        let strictIsolator = SoundIsolator(model: strictModel)
        let mono44 = TestAudio.voice(seconds: 0.1, sampleRate: 44_100)
        let mono48 = TestAudio.voice(seconds: 0.1, sampleRate: 48_000)

        // 44.1 kHz stereo with `.perChannel` fails with `.unsupportedAudioFormat` and creates no executors.
        await #expect {
            _ = try await strictIsolator.isolate(
                try TestAudio.buffer([mono44, mono44], sampleRate: 44_100),
                options: IsolationOptions(channelPolicy: .perChannel)
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        // 44.1 kHz mono also fails before executor creation (for both 0-frame and non-empty buffers).
        await #expect {
            _ = try await strictIsolator.isolate(try TestAudio.buffer([[]], sampleRate: 44_100))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        await #expect {
            _ = try await strictIsolator.isolate(try TestAudio.buffer([mono44], sampleRate: 44_100))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        // 48 kHz stereo fails because `supportsChannelPolicy` is false.
        await #expect {
            _ = try await strictIsolator.isolate(try TestAudio.buffer([mono48, mono48], sampleRate: 48_000))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        // Unsupported-rate input containing NaN fails with `.unsupportedAudioFormat` before `Intake` runs,
        // proving format validation precedes sample conversion for both buffer and stream isolation.
        var nan44 = mono44
        nan44[0] = .nan
        let nan44Buffer = try TestAudio.buffer([nan44], sampleRate: 44_100)
        await #expect {
            _ = try await strictIsolator.isolate(nan44Buffer)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        await #expect {
            for try await _ in strictIsolator.streamIsolation(of: Buffers([nan44Buffer])) {}
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        // Direct public `SoundIsolationRequest.validate(for:)` checks.
        #expect {
            try SoundIsolationRequest(
                sound: SoundIsolator.Sound(rawValue: "music"),
                sampleRate: 48_000,
                channelCount: 1
            ).validate(for: strictMonoCaps)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedSound
        }
        #expect {
            try SoundIsolationRequest(sound: .voice, sampleRate: .nan, channelCount: 1).validate(for: strictMonoCaps)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            try SoundIsolationRequest(sound: .voice, sampleRate: 44_100, channelCount: 1).validate(for: strictMonoCaps)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect {
            try SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 2).validate(for: strictMonoCaps)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        try SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1).validate(for: strictMonoCaps)
        try SoundIsolationRequest(sound: .voice, sampleRate: 44_100, channelCount: 2)
            .validate(for: SoundIsolationCapabilities())
        #expect(await strictExecutors.value == 0)

        // 48 kHz mono succeeds even with `.perChannel` (tuning option is ignored on mono input).
        let strictResult = try await strictIsolator.isolate(
            try TestAudio.buffer([mono48], sampleRate: 48_000),
            options: IsolationOptions(channelPolicy: .perChannel)
        )
        #expect(strictResult.buffer.frameLength == mono48.count)
        #expect(await strictExecutors.value == 1)

        // A stereo-only model rejects mono input with `.unsupportedAudioFormat` before creating an executor.
        let stereoOnlyCaps = SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .any,
            nativeChannels: .exact(2),
            resamplesOtherSampleRates: false,
            supportsChannelPolicy: false
        )
        let stereoExecutors = Counter()
        let stereoModel = StandInModel(
            sampleRate: nil,
            channelCount: 2,
            customCapabilities: stereoOnlyCaps,
            executors: stereoExecutors
        )
        await #expect {
            _ = try await SoundIsolator(model: stereoModel).isolate(try TestAudio.buffer([mono48]))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }
        #expect(await stereoExecutors.value == 0)
        // Stereo input succeeds and ignores `.perChannel`.
        let stereoResult = try await SoundIsolator(model: stereoModel).isolate(
            try TestAudio.buffer([mono48, mono48]),
            options: IsolationOptions(channelPolicy: .perChannel)
        )
        #expect(stereoResult.buffer.format.channelCount == 2)
        #expect(await stereoExecutors.value == 1)

        // When `resamplesOtherSampleRates` is false and native rates are runtime-determined,
        // a differing executor rate is refused instead of silently resampled.
        let noResampleCaps = SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .runtimeDetermined,
            nativeChannels: .exact(1),
            resamplesOtherSampleRates: false,
            supportsChannelPolicy: true
        )
        let noResampleModel = StandInModel(sampleRate: 48_000, channelCount: 1, customCapabilities: noResampleCaps)
        await #expect {
            _ = try await SoundIsolator(model: noResampleModel).isolate(
                try TestAudio.buffer([mono44], sampleRate: 44_100)
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedAudioFormat
        }

        // First executor validation runs before creating remaining per-channel executors.
        let badRateExecutors = Counter()
        let badRateModel = StandInModel(sampleRate: 1e12, channelCount: 1, executors: badRateExecutors)
        await #expect {
            _ = try await SoundIsolator(model: badRateModel).isolate(
                try TestAudio.buffer([mono48, mono48, mono48, mono48]),
                options: IsolationOptions(channelPolicy: .perChannel)
            )
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
        #expect(await badRateExecutors.value == 1)

        // An executor whose rate or channel count contradicts declared native capabilities is `.invalidResult`
        // before converters or remaining per-channel lanes are created.
        let declaredStereo48 = SoundIsolationCapabilities(
            sounds: [.voice],
            nativeSampleRates: .fixed(48_000),
            nativeChannels: .exact(2),
            resamplesOtherSampleRates: true,
            supportsChannelPolicy: true
        )
        for (executorRate, executorChannels) in [(44_100.0, 1), (48_000.0, 1), (44_100.0, 2)] {
            let count = Counter()
            let contradictingModel = StandInModel(
                sampleRate: executorRate,
                channelCount: executorChannels,
                customCapabilities: declaredStereo48,
                executors: count
            )
            await #expect {
                _ = try await SoundIsolator(model: contradictingModel).isolate(
                    try TestAudio.buffer([mono48, mono48], sampleRate: 48_000),
                    options: IsolationOptions(channelPolicy: .perChannel)
                )
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .invalidResult
            }
            #expect(await count.value == 1)
        }

        // Unknown (`.runtimeDetermined`) native declarations still allow the executor's rate and channel count.
        let unknownModel = StandInModel(
            sampleRate: 44_100,
            channelCount: 1,
            customCapabilities: SoundIsolationCapabilities()
        )
        let unknownResult = try await SoundIsolator(model: unknownModel).isolate(
            try TestAudio.buffer([mono48, mono48], sampleRate: 48_000)
        )
        #expect(unknownResult.buffer.frameLength == mono48.count)
    }

    // MARK: - Values that a caller or an engine supplies

    /// An executor can change `AudioSamples.channels` so that the channels differ in length.
    @Test(arguments: [false, true])
    func outputWithUnequalChannelsIsAnError(atTheEnd: Bool) async throws {
        let isolator = SoundIsolator(model: MalformedModel(atTheEnd: atTheEnd))
        let stereo = [TestAudio.voice(seconds: 0.1, seed: 1), TestAudio.voice(seconds: 0.1, seed: 2)]
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer(stereo))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
    }

    @Test(arguments: [Double.infinity, .nan, -48_000, 0, 1e12])
    func executorWithAnInvalidSampleRateIsAnError(sampleRate: Double) async throws {
        let isolator = SoundIsolator(model: StandInModel(sampleRate: sampleRate))
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([input]))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
    }

    /// The resampler returns its output in blocks, so a large ratio of the rates needs no large buffer.
    @Test func executorAtAVeryHighSampleRateKeepsTheLength() async throws {
        // 2,000 frames at 8 kHz are 96,000 frames at 384 kHz, which is more than one block.
        let short = Array(TestAudio.voice(seconds: 0.25, sampleRate: 8_000))
        let isolator = SoundIsolator(model: StandInModel(sampleRate: 384_000, gain: 1))
        let audio = try await isolator.isolate(try TestAudio.buffer([short], sampleRate: 8_000))
        #expect(audio.buffer.frameLength == 2_000)
        #expect(TestAudio.channels(audio.buffer)[0].allSatisfy { $0.isFinite })
    }

    @Test(arguments: [
        (
            SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: -1),
            SoundIsolationError.Kind.invalidAudio
        ),
        (SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 0), .invalidAudio),
        (SoundIsolationRequest(sound: .voice, sampleRate: -1, channelCount: 1), .invalidAudio),
        (SoundIsolationRequest(sound: .voice, sampleRate: .nan, channelCount: 1), .invalidAudio),
        (SoundIsolationRequest(sound: .voice, sampleRate: .infinity, channelCount: 2), .invalidAudio),
        (SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 65_536), .unsupportedAudioFormat),
        (SoundIsolationRequest(sound: .voice, sampleRate: 16_777_217, channelCount: 1), .unsupportedAudioFormat),
    ])
    func systemModelRefusesAnInvalidRequest(
        request: SoundIsolationRequest,
        expectedKind: SoundIsolationError.Kind
    ) async throws {
        try #require(SystemSoundIsolationModel().isAvailable)
        await #expect {
            _ = try await SystemSoundIsolationModel().makeExecutor(for: request)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == expectedKind
        }
    }

    @Test(arguments: [Float.nan, .infinity, -.infinity] as [Float])
    func nonfiniteSamplesAreRefusedBeforeReachingEngine(badValue: Float) async throws {
        let executors = Counter()
        let isolator = SoundIsolator(model: StandInModel(executors: executors))
        var samples = TestAudio.voice(seconds: 0.1)
        samples[10] = badValue
        let buffer = try TestAudio.buffer([samples])
        await #expect {
            _ = try await isolator.isolate(buffer)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect(await executors.value == 0)

        await #expect {
            _ = try await TestAudio.collect(isolator.streamIsolation(of: Buffers([buffer])))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect(await executors.value == 0)
    }

    @Test func engineErrorKeepsItsCause() async throws {
        struct EngineFailure: Error {}
        let isolator = SoundIsolator(model: StandInModel(failure: EngineFailure()))
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([input]))
        } throws: { error in
            guard let error = error as? SoundIsolationError, error.kind == .backendFailure else { return false }
            return error.underlyingError is EngineFailure && error.context.underlyingError is EngineFailure
        }

        let missing = SoundIsolator(model: StandInModel(failure: SoundIsolationError.assetsUnavailable("None.")))
        await #expect {
            _ = try await missing.isolate(try TestAudio.buffer([input]))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .assetsUnavailable
        }
    }

    @Test func sourceErrorIsRethrownUnchanged() async throws {
        struct SourceFailure: Error {}
        let first = try TestAudio.buffer([input])
        var sent = false
        let source = Buffers {
            if sent { throw SourceFailure() }
            sent = true
            return first
        }
        let isolator = SoundIsolator(model: StandInModel())
        await #expect(throws: SourceFailure.self) {
            _ = try await TestAudio.collect(isolator.streamIsolation(of: source))
        }
    }

    @Test func formatChangeDuringAStreamIsAnError() async throws {
        let buffers = [
            try TestAudio.buffer([input]),
            try TestAudio.buffer([input], sampleRate: 44_100),
        ]
        let isolator = SoundIsolator(model: StandInModel())
        await #expect {
            _ = try await TestAudio.collect(isolator.streamIsolation(of: Buffers(buffers)))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
    }

    @Test func cancellationStopsAStream() async throws {
        let isolator = SoundIsolator(model: StandInModel())
        let input = input
        let task = Task {
            let buffer = try TestAudio.buffer([input])
            let source = Buffers { buffer }
            var frames = 0
            for try await audio in isolator.streamIsolation(of: source) {
                frames += Int(audio.buffer.frameLength)
                if frames > 200_000 { withUnsafeCurrentTask { $0?.cancel() } }
            }
            return frames
        }
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }

    /// `AsyncStream` ends without an error when the task that waits for it is cancelled.
    /// The isolator does not read that as the end of the input.
    @Test func cancellationWhileTheSourceWaitsThrows() async throws {
        let finished = Counter()
        let isolator = SoundIsolator(model: StandInModel(latency: 100, afterFinish: { await finished.increment() }))
        let (buffers, continuation) = AsyncStream<AudioInput>.makeStream()
        defer { continuation.finish() }
        let requests = Mutex(0)
        let source = CountedSource(base: buffers) { requests.withLock { $0 += 1 } }
        continuation.yield(AudioInput(buffer: try TestAudio.buffer([input])))
        let task = Task {
            var frames = 0
            for try await audio in isolator.streamIsolation(of: source) {
                frames += Int(audio.buffer.frameLength)
            }
            return frames
        }
        // The stream took the first input and asked for a second, which never comes.
        try await waitUntil("the stream waits for input") { requests.withLock { $0 } == 2 }
        task.cancel()

        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
        // The engine was not asked for the rest of its output.
        #expect(await finished.value == 0)
    }

    /// The single-buffer method checks for cancellation before it reads the buffer,
    /// and again after the engine's last call, so a cancelled task never gets a result.
    @Test func cancellationStopsOneBuffer() async throws {
        let executors = Counter()
        let input = input
        let before = Task {
            let buffer = try TestAudio.buffer([input])
            withUnsafeCurrentTask { $0?.cancel() }
            return try await SoundIsolator(model: StandInModel(executors: executors)).isolate(buffer)
        }
        await #expect(throws: CancellationError.self) { _ = try await before.value }
        #expect(await executors.value == 0)

        // The engine returns from `finish()` after the task was cancelled in it.
        let model = StandInModel(afterFinish: { withUnsafeCurrentTask { $0?.cancel() } })
        let during = Task { try await SoundIsolator(model: model).isolate(try TestAudio.buffer([input])) }
        await #expect(throws: CancellationError.self) { _ = try await during.value }

        // A zero-latency stream whose task is cancelled in `finish()` with no tail throws `CancellationError`,
        // rather than ending silently with `nil`.
        let streamDuringFinish = Task {
            let buffer = try TestAudio.buffer([input])
            var frames = 0
            for try await audio in SoundIsolator(model: model).streamIsolation(of: Buffers([buffer])) {
                frames += Int(audio.buffer.frameLength)
            }
            return frames
        }
        await #expect(throws: CancellationError.self) { _ = try await streamDuringFinish.value }
    }

    /// Cancellation during per-channel executor setup stops before creating the remaining executors.
    @Test func cancellationDuringPerChannelSetupStopsRemainingExecutors() async throws {
        struct CancellingModel: SoundIsolationModel {
            let created: Counter
            var availability: Availability<Never> { .available }

            func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
                await created.increment()
                withUnsafeCurrentTask { $0?.cancel() }
                return StandInExecutor(
                    sampleRate: request.sampleRate,
                    channelCount: 1,
                    latency: 0,
                    gain: 0.5,
                    blockSize: 1,
                    extraFrames: 0
                )
            }
        }
        let created = Counter()
        let channels = (1 ... 4).map { TestAudio.voice(seconds: 0.1, seed: UInt64($0)) }
        let task = Task {
            try await SoundIsolator(model: CancellingModel(created: created)).isolate(
                try TestAudio.buffer(channels),
                options: IsolationOptions(channelPolicy: .perChannel)
            )
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
        #expect(await created.value == 1)
    }

    /// Cancellation by one lane's executor stops later lanes from running in both `process` and `finish`.
    @Test(arguments: [false, true])
    func cancellationBetweenLanesStopsRemainingLanes(duringFinish: Bool) async throws {
        let processCalls = Mutex(0)
        let finishCalls = Counter()
        let model = StandInModel(
            channelCount: 1,
            afterProcess: { _ in
                processCalls.withLock { $0 += 1 }
                if !duringFinish { withUnsafeCurrentTask { $0?.cancel() } }
            },
            afterFinish: {
                await finishCalls.increment()
                if duringFinish { withUnsafeCurrentTask { $0?.cancel() } }
            }
        )
        let channels = (1 ... 3).map { TestAudio.voice(seconds: 0.1, seed: UInt64($0)) }
        let task = Task {
            try await SoundIsolator(model: model).isolate(
                try TestAudio.buffer(channels),
                options: IsolationOptions(channelPolicy: .perChannel)
            )
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
        if duringFinish {
            #expect(processCalls.withLock { $0 } == 3)
            #expect(await finishCalls.value == 1)
        } else {
            #expect(processCalls.withLock { $0 } == 1)
            #expect(await finishCalls.value == 0)
        }
    }

    @Test func failureEndsTheStream() async throws {
        struct SourceFailure: Error {}
        let buffer = try TestAudio.buffer([Array(input.prefix(1_000))])
        let calls = Mutex(0)
        let source = Buffers {
            let call = calls.withLock { value in
                value += 1
                return value
            }
            if call == 2 { throw SourceFailure() }
            return buffer
        }
        var iterator = SoundIsolator(model: StandInModel()).streamIsolation(of: source).makeAsyncIterator()
        #expect(try await iterator.next()?.buffer.frameLength == 1_000)
        await #expect(throws: SourceFailure.self) {
            _ = try await iterator.next()
        }
        // The source would return more audio, but the stream ended with the error.
        #expect(try await iterator.next() == nil)
        #expect(try await iterator.next() == nil)
        #expect(calls.withLock { $0 } == 2)
    }

    @Test func engineFailureEndsTheStream() async throws {
        struct EngineFailure: Error {}
        let buffer = try TestAudio.buffer([Array(input.prefix(1_000))])
        let calls = Mutex(0)
        let model = StandInModel(afterProcess: { frames in
            calls.withLock { $0 += 1 }
            if frames > 1_000 { throw EngineFailure() }
        })
        var iterator = SoundIsolator(model: model).streamIsolation(of: Buffers { buffer }).makeAsyncIterator()
        #expect(try await iterator.next()?.buffer.frameLength == 1_000)
        await #expect {
            _ = try await iterator.next()
        } throws: { error in
            guard let error = error as? SoundIsolationError, error.kind == .backendFailure else { return false }
            return error.underlyingError is EngineFailure
        }
        #expect(try await iterator.next() == nil)
        // The engine was not called again with the audio that failed or with new audio.
        #expect(calls.withLock { $0 } == 2)
    }

    /// A completed or failed stream iterator drops its executor and source even while the iterator stays alive.
    @Test func finishedOrFailedIteratorReleasesExecutor() async throws {
        struct Boom: Error {}
        final class WeakBox: @unchecked Sendable {
            weak var executor: StandInExecutor?
        }
        struct TrackingModel: SoundIsolationModel {
            let box: WeakBox
            let failAfterFrames: Int?
            var availability: Availability<Never> { .available }

            func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
                let afterProcess: (@Sendable (Int) throws -> Void)?
                if let failAfterFrames {
                    afterProcess = { frames in
                        if frames > failAfterFrames { throw Boom() }
                    }
                } else {
                    afterProcess = nil
                }
                let executor = StandInExecutor(
                    sampleRate: request.sampleRate,
                    channelCount: 1,
                    latency: 100,
                    gain: 0.5,
                    blockSize: 1,
                    extraFrames: 0,
                    afterProcess: afterProcess
                )
                box.executor = executor
                return executor
            }
        }

        // Completed iterator: observe a live executor mid-stream, then nil after draining while iterator stays alive.
        let completedBox = WeakBox()
        let chunk = try TestAudio.buffer([Array(input.prefix(1_000))])
        var completed = SoundIsolator(model: TrackingModel(box: completedBox, failAfterFrames: nil))
            .streamIsolation(of: Buffers([chunk, chunk]))
            .makeAsyncIterator()
        #expect(try await completed.next() != nil)
        #expect(completedBox.executor != nil)
        while try await completed.next() != nil {}
        #expect(completedBox.executor == nil)
        withExtendedLifetime(completed) {}

        // Failed iterator: observe a live executor mid-stream, assert the exact injected `Boom` cause,
        // and confirm the executor is released while the iterator stays alive.
        let failedBox = WeakBox()
        var failed = SoundIsolator(model: TrackingModel(box: failedBox, failAfterFrames: 1_000))
            .streamIsolation(of: Buffers([chunk, chunk]))
            .makeAsyncIterator()
        #expect(try await failed.next() != nil)
        #expect(failedBox.executor != nil)
        await #expect {
            _ = try await failed.next()
        } throws: { error in
            guard let error = error as? SoundIsolationError, error.kind == .backendFailure else { return false }
            return error.underlyingError is Boom
        }
        #expect(failedBox.executor == nil)
        withExtendedLifetime(failed) {}
    }

    /// Overlapping `next()` calls on two copies of the same stream iterator are rejected with `.invalidState`,
    /// without allowing the overlapping call to enter the underlying source.
    @MainActor @Test func overlappingCallsOnCopiedStreamIteratorThrowInvalidState() async throws {
        struct OverlapEnteredSourceError: Error {}
        final class RejectOverlapSource: AsyncSequence, Sendable {
            typealias Element = AudioInput
            let base: AsyncStream<AudioInput>
            let activeCalls = Mutex(0)
            let onEnter: @Sendable () -> Void

            init(base: AsyncStream<AudioInput>, onEnter: @escaping @Sendable () -> Void) {
                self.base = base
                self.onEnter = onEnter
            }

            struct AsyncIterator: AsyncIteratorProtocol {
                var base: AsyncStream<AudioInput>.AsyncIterator
                let source: RejectOverlapSource

                mutating func next() async throws -> AudioInput? {
                    let entered = source.activeCalls.withLock { count -> Int in
                        count += 1
                        return count
                    }
                    if entered > 1 {
                        source.activeCalls.withLock { $0 -= 1 }
                        throw OverlapEnteredSourceError()
                    }
                    defer { source.activeCalls.withLock { $0 -= 1 } }
                    source.onEnter()
                    return await base.next()
                }
            }

            func makeAsyncIterator() -> AsyncIterator {
                AsyncIterator(base: base.makeAsyncIterator(), source: self)
            }
        }

        let (buffers, continuation) = AsyncStream<AudioInput>.makeStream()
        defer { continuation.finish() }
        let requests = Mutex(0)
        let source = RejectOverlapSource(base: buffers) { requests.withLock { $0 += 1 } }
        var first = SoundIsolator(model: StandInModel()).streamIsolation(of: source).makeAsyncIterator()
        var copy = first

        let pending = Task { @MainActor in
            try await first.next()
        }
        try await waitUntil("first iterator waits for source") { requests.withLock { $0 } == 1 }

        await #expect {
            _ = try await copy.next()
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidState
        }

        // The first call still completes cleanly once input arrives.
        let piece = try TestAudio.buffer([Array(input.prefix(256))])
        continuation.yield(AudioInput(buffer: piece))
        continuation.finish()
        let received = try await pending.value
        #expect(received?.buffer.frameLength == 256)
    }

    /// The comparison that the tests use fails for a signal that is not finite.
    @Test func differenceOfSignalsThatAreNotFiniteIsInfinite() {
        let signal: [Float] = [0, 0.5, -0.5, 1]
        #expect(TestAudio.maximumDifference(signal, signal) == 0)
        #expect(TestAudio.maximumDifference(signal, [0, 0.5, -0.25, 1]) == 0.25)
        #expect(TestAudio.maximumDifference(signal, [0, 0.5, -0.5]) == .infinity)
        for value in [Float.nan, .infinity, -.infinity] {
            var other = signal
            other[2] = value
            #expect(TestAudio.maximumDifference(signal, other) == .infinity)
            #expect(TestAudio.maximumDifference(other, signal) == .infinity)
            #expect(TestAudio.maximumDifference(other, other) == .infinity)
            #expect(!(TestAudio.maximumDifference(other, other) < 1e-6))
        }
        let nans = [Float](repeating: .nan, count: 4)
        #expect(!(TestAudio.maximumDifference(nans, signal) <= 1e-4))
    }

    /// A frame position is any 64-bit value. The end of the range stops at the largest one.
    @Test func timeRangeAtTheLargestPositionDoesNotOverflow() throws {
        let buffer = try TestAudio.buffer([[0, 0]], sampleRate: 48_000)
        let audio = IsolatedAudio(buffer: buffer, source: buffer, framePosition: .max - 1)
        #expect(audio.timeRange.start.value == .max - 1)
        #expect(audio.timeRange.end.value == .max)
    }

    /// A sample rate that is not a whole number keeps its fraction in the time range.
    /// A rate rounded to 44,101 Hz would be wrong by 20 ms after one hour.
    @Test func timeRangeKeepsAFractionalSampleRate() throws {
        let sampleRate = 44_100.5
        let buffer = try TestAudio.buffer([Array(repeating: 0, count: 1_024)], sampleRate: sampleRate)
        let hour = AVAudioFramePosition(sampleRate * 3_600)
        let first = IsolatedAudio(buffer: buffer, source: buffer, framePosition: hour)
        let second = IsolatedAudio(buffer: buffer, source: buffer, framePosition: hour + 1_024)

        #expect(abs(first.timeRange.start.seconds - Double(hour) / sampleRate) < 1e-8)
        #expect(abs(first.timeRange.duration.seconds - 1_024 / sampleRate) < 1e-8)
        #expect(first.timeRange.end == second.timeRange.start)

        // A whole rate stays exact, with the rate as the time scale.
        let whole = IsolatedAudio(
            buffer: try TestAudio.buffer([[0, 0, 0]]),
            source: try TestAudio.buffer([[0, 0, 0]]),
            framePosition: 48_001
        )
        #expect(whole.timeRange.start == CMTime(value: 48_001, timescale: 48_000))
        #expect(whole.timeRange.duration == CMTime(value: 3, timescale: 48_000))
    }

    @Test func errorContextCarriesDebugDescriptionAndUnderlyingError() {
        struct Cause: LocalizedError {
            var errorDescription: String? { "disk full" }
        }
        let error = SoundIsolationError.backendFailure(underlying: Cause())
        #expect(error.kind == .backendFailure)
        #expect(error.context.debugDescription == "Sound isolation failed: disk full")
        #expect(error.errorDescription == error.context.debugDescription)
        #expect(error.underlyingError is Cause)

        let constructed = SoundIsolationError(
            kind: .unsupportedOutput,
            context: .init(debugDescription: "Bad extension.")
        )
        #expect(constructed.kind == .unsupportedOutput)
        #expect(constructed.message == "Bad extension.")
        #expect(constructed.underlyingError == nil)
    }

    @Test(arguments: [-0.01, 1.01, 2.0, Float.nan, .infinity, -.infinity] as [Float])
    func mixedRejectsInvalidBackgroundLevel(level: Float) async throws {
        let audio = try await SoundIsolator(model: StandInModel()).isolate(try TestAudio.buffer([input]))
        #expect {
            _ = try audio.mixed(backgroundLevel: level)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .unsupportedConfiguration
        }
    }

    @Test func audioSamplesInitializersRejectInvalidShapes() throws {
        #expect {
            _ = try AudioSamples(channels: [])
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channels: [[0, 1], [0]])
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 0)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: -1)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 65_536)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 0, frameCount: 10)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: -1, frameCount: 4)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 2, frameCount: -1)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 1, frameCount: Int.max)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        #expect {
            _ = try AudioSamples(channelCount: 65_535, frameCount: 100_000)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidAudio
        }
        let valid = try AudioSamples(channelCount: 2, frameCount: 3)
        #expect(valid.channelCount == 2)
        #expect(valid.frameCount == 3)

        // Downmixing extreme finite Float values accumulates in Double without overflowing to infinity.
        let extreme = try AudioSamples(channels: [
            [Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude],
            [Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude],
        ])
        let downmixed = extreme.downmixed()
        #expect(downmixed.allSamplesFinite)
        #expect(downmixed.channels == [[Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude]])
    }

    @Test(arguments: [false, true], [Float.nan, .infinity, -.infinity] as [Float])
    func nonfiniteExecutorOutputIsInvalidResult(atTheEnd: Bool, badValue: Float) async throws {
        struct NonfiniteExecutor: SoundIsolationExecutor {
            let sampleRate: Double
            let atTheEnd: Bool
            let badValue: Float
            let channelCount = 1
            let latency = 0

            func process(_ input: AudioSamples) throws -> AudioSamples {
                guard !atTheEnd else { return input }
                var values = input.channels[0]
                if !values.isEmpty { values[0] = badValue }
                return try AudioSamples(channels: [values])
            }

            func finish() throws -> AudioSamples {
                atTheEnd ? try AudioSamples(channels: [[badValue]]) : try AudioSamples(channelCount: 1)
            }
        }
        struct NonfiniteModel: SoundIsolationModel {
            let atTheEnd: Bool
            let badValue: Float
            var availability: Availability<Never> { .available }
            func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
                NonfiniteExecutor(sampleRate: request.sampleRate, atTheEnd: atTheEnd, badValue: badValue)
            }
        }
        let isolator = SoundIsolator(model: NonfiniteModel(atTheEnd: atTheEnd, badValue: badValue))
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([Array(input.prefix(128))]))
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
    }

    /// Finite alternating extreme outputs from an executor running at another sample rate can ring past
    /// `Float.greatestFiniteMagnitude` during output resampling; the post-resampler check rejects that
    /// nonfinite output as `.invalidResult`.
    @Test func resampledNonfiniteOutputIsInvalidResult() async throws {
        struct ExtremeOutputExecutor: SoundIsolationExecutor {
            let sampleRate: Double = 44_100
            let channelCount = 1
            let latency = 0

            func process(_ input: AudioSamples) throws -> AudioSamples {
                // A step edge at Float.greatestFiniteMagnitude triggers Gibbs ringing past Float.greatestFiniteMagnitude
                // during 44.1 kHz -> 48 kHz sinc resampling, producing +/-infinity from finite executor samples.
                let squareWave = (0 ..< input.frameCount).map {
                    ($0 / 16).isMultiple(of: 2) ? Float.greatestFiniteMagnitude : -Float.greatestFiniteMagnitude
                }
                return try AudioSamples(channels: [squareWave])
            }

            func finish() throws -> AudioSamples {
                try AudioSamples(channelCount: 1)
            }
        }
        struct ExtremeOutputModel: SoundIsolationModel {
            var availability: Availability<Never> { .available }
            func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
                ExtremeOutputExecutor()
            }
        }

        let isolator = SoundIsolator(model: ExtremeOutputModel())
        await #expect {
            _ = try await isolator.isolate(try TestAudio.buffer([Array(input.prefix(1_024))], sampleRate: 48_000))
        } throws: { error in
            guard let error = error as? SoundIsolationError, error.kind == .invalidResult else { return false }
            return error.message.contains("Resampling")
        }
    }

    /// Even when source and isolated samples are each finite, a background difference (`source - isolated`)
    /// that overflows Float32 is rejected as `.invalidResult` for both buffer and stream isolation.
    @Test func backgroundDifferenceOverflowIsInvalidResult() async throws {
        let extreme = try TestAudio.buffer([[Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude]])
        let isolator = SoundIsolator(model: StandInModel(gain: -1))
        await #expect {
            _ = try await isolator.isolate(extreme)
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
        await #expect {
            for try await _ in isolator.streamIsolation(of: Buffers([extreme])) {}
        } throws: { error in
            (error as? SoundIsolationError)?.kind == .invalidResult
        }
    }

    @Test func assetRequestRunsOnlyWhenAsked() async throws {
        let count = Counter()
        let request = AssetInstallationRequest(progress: Progress(totalUnitCount: 1)) {
            await count.increment()
        }
        #expect(await count.value == 0)
        try await request.downloadAndInstall()
        #expect(await count.value == 1)
        #expect(try await SoundIsolator(model: StandInModel()).assetInstallationRequest() == nil)
    }
}

/// An engine for two channels whose output has channels of different lengths.
struct MalformedModel: SoundIsolationModel {
    /// Whether the malformed output comes from `finish` and not from `process`.
    let atTheEnd: Bool

    var availability: Availability<Never> { .available }

    func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
        Executor(sampleRate: request.sampleRate, atTheEnd: atTheEnd)
    }

    struct Executor: SoundIsolationExecutor {
        let sampleRate: Double
        let atTheEnd: Bool
        var channelCount: Int { 2 }
        var latency: Int { 0 }

        func process(_ input: AudioSamples) -> AudioSamples {
            atTheEnd ? input : malformed(input)
        }

        func finish() -> AudioSamples {
            atTheEnd
                ? malformed(AudioSamples(uncheckedChannelCount: 2, frameCount: 8))
                : AudioSamples(uncheckedChannelCount: 2)
        }

        private func malformed(_ samples: AudioSamples) -> AudioSamples {
            var samples = samples
            samples.channels[1].removeLast(3)
            return samples
        }
    }
}

actor Counter {
    var value = 0
    func increment() { value += 1 }
}

/// A source that records both iterator creation and reads.
struct ObservedSource: AsyncSequence {
    typealias Element = AudioInput
    typealias Failure = any Error

    let onMakeIterator: @Sendable () -> Void
    let onNext: @Sendable () async throws -> AudioInput?

    func makeAsyncIterator() -> Iterator {
        onMakeIterator()
        return Iterator(onNext: onNext)
    }

    struct Iterator: AsyncIteratorProtocol {
        let onNext: @Sendable () async throws -> AudioInput?

        mutating func next() async throws -> AudioInput? {
            try await onNext()
        }
    }
}

/// A source that reports each request for input before it waits for its base.
struct CountedSource: AsyncSequence {
    typealias Element = AudioInput
    typealias Failure = Never

    let base: AsyncStream<AudioInput>
    let onRequest: @Sendable () -> Void

    func makeAsyncIterator() -> Iterator {
        Iterator(base: base.makeAsyncIterator(), onRequest: onRequest)
    }

    struct Iterator: AsyncIteratorProtocol {
        var base: AsyncStream<AudioInput>.Iterator
        let onRequest: @Sendable () -> Void

        mutating func next() async -> AudioInput? {
            onRequest()
            return await base.next()
        }
    }
}
