#if MLX
    import Foundation
    import Synchronization

    /// A model that isolates voice with Inworld's Voice Isolator, which runs on the GPU with MLX.
    ///
    /// The type exists when the package is built with the `MLX` trait.
    /// The model is Inworld's offline checkpoint for speech,
    /// in a Swift port whose output matches Inworld's reference renders.
    /// The default is `voice-isolator-v1`.
    ///
    /// The model needs one file, `denoiser.safetensors`, which isolation never downloads.
    /// The file is 256 MB for version 1 and 524 MB for version 1.5.
    /// Install it first:
    ///
    /// ```swift
    /// let isolator = SoundIsolator(model: InworldSoundIsolationModel())
    /// if let request = try await isolator.assetInstallationRequest() {
    ///     try await request.downloadAndInstall()
    /// }
    /// try await isolator.isolate(contentsOf: recording, to: voice)
    /// ```
    ///
    /// ## Choose a version
    ///
    /// Version 1.5 has a ``Policy``, the choice of whose voice to keep.
    /// The default is ``Policy/foreground``, the main speaker.
    /// Use ``Policy/both`` to keep everyone who talks, such as in an interview.
    ///
    /// ```swift
    /// let model = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
    /// ```
    ///
    /// The versions treat a room differently.
    /// As Inworld describes them, version 1 removes the late part of the room's reverberation,
    /// and version 1.5 keeps the voice in its room, with the natural reverberation.
    ///
    /// The package runs the part of version 1.5 that isolates speech.
    /// It does not run the part that separates sung vocals from music.
    ///
    /// ## Format and timing
    ///
    /// The network takes one channel at 48 kHz.
    /// The isolator resamples other rates,
    /// and ``IsolationOptions/channelPolicy`` applies to input with two or more channels.
    ///
    /// The network works in windows of 8 seconds that overlap by 2 seconds.
    /// The package places the windows as Inworld's offline render does:
    /// every window is a full one, and the last window ends at the end of the audio.
    /// Audio that is shorter than one window is one short window.
    /// A stream gives the same frames as a file with the same audio, and it gives them later:
    /// the first frames after 8 seconds of input, then 6 seconds for each further 6 seconds of input,
    /// and the last frames after the input ends.
    /// The delay is too long for a conversation.
    /// Use this model for recordings.
    ///
    /// The model is slower than ``SystemSoundIsolationModel`` and uses much more memory.
    /// On an Apple M4 Max on 2026-11-20, version 1 isolated about 10 seconds of audio in each second,
    /// and the process had a peak memory footprint of 4.2 to 4.6 GB, whatever the length of the audio.
    /// On 2026-12-29, the peak was 4.0 to 5.0 GB with version 1.5 for one minute of audio.
    /// Streams that are open at the same time share the loaded weights and render their windows in turn.
    ///
    /// The model limits MLX's cache of free GPU buffers, `Memory.cacheLimit`, to 512 MiB
    /// while its weights are loaded.
    /// The limit is one setting for the whole process,
    /// so it also applies to other MLX code in the app during that time.
    /// When an isolation or a stream loads the weights,
    /// the model saves the current limit and sets 512 MiB, unless the limit is already 512 MiB or lower.
    /// When the model releases the weights after the last isolation or stream that uses them ends,
    /// it frees the cached buffers and puts the saved limit back,
    /// but only if the limit is still 512 MiB.
    ///
    /// The app, or another package that uses MLX, can change the same setting at any time,
    /// and the model leaves a limit other than 512 MiB as it is.
    /// When two packages each save the limit and put it back,
    /// the limit that remains depends on which one releases last,
    /// and it can be 512 MiB after both release.
    /// An app that sets its own limit should set it again after its last isolation or stream ends.
    /// The model cannot tell an app's limit of exactly 512 MiB from its own,
    /// so it replaces that limit with the saved one.
    ///
    /// The first render in a process takes longer than the others,
    /// because Metal compiles the network's GPU kernels or reads them from its cache for the app.
    /// With an empty cache, the first render took about 2.4 seconds longer.
    /// To keep that time away from the user's first recording,
    /// isolate a tenth of a second of silence with ``SoundIsolator/isolate(_:options:)``
    /// after the app starts.
    ///
    /// The trait supports macOS on Apple silicon.
    /// The model compiles for iOS, but it is not run there,
    /// and one window needs more memory than iOS gives to most apps.
    public struct InworldSoundIsolationModel: SoundIsolationModel {
        /// The source of the checkpoint file.
        ///
        /// More asset sources can be added in future minor releases, so construct values with the static factories.
        public struct Assets: Sendable, Hashable {
            enum Storage: Sendable, Hashable {
                case release(InworldRelease)
                case file(URL)
            }

            let storage: Storage

            private init(_ storage: Storage) {
                self.storage = storage
            }

            /// The pinned checkpoint of version 1, `voice-isolator-v1` (256 MB), which an ``AssetInstallationRequest`` downloads from Hugging Face
            /// into the Hugging Face cache and verifies.
            ///
            /// The cache is `~/.cache/huggingface/hub`, or the directory that
            /// the `HF_HUB_CACHE` or `HF_HOME` environment variable names.
            /// In a sandboxed app, it is `Application Support/AnySoundIsolator/HuggingFace/hub`
            /// in the app's container, which the package excludes from backups.
            public static let builtIn = Assets(.release(.v1))

            /// The pinned checkpoint of version 1.5, `voice-isolator-v1.5` (524 MB),
            /// which an ``AssetInstallationRequest`` downloads and verifies in the same way as ``builtIn``.
            ///
            /// This checkpoint has a choice of ``InworldSoundIsolationModel/Policy``.
            public static let builtInV1_5 = Assets(.release(.v1_5))

            /// A copy of `denoiser.safetensors` that the app supplies, of either version.
            ///
            /// The model uses the file as it is, and neither downloads it nor verifies its digest.
            /// Supplied checkpoint files must be regular files no larger than 1 GiB.
            public static func file(_ url: URL) -> Assets {
                Assets(.file(url.isFileURL ? url.standardizedFileURL : url))
            }
        }

        /// Whose voice the model keeps when more than one person talks.
        ///
        /// Version 1.5 of the checkpoint has these policies.
        /// Version 1 has none: it always keeps the main speaker, and it refuses every policy.
        ///
        /// More policies can be added in future minor releases, so compare values rather than switching exhaustively.
        public struct Policy: Sendable, Hashable, CustomStringConvertible {
            private enum Kind: String, Sendable, Hashable {
                case foreground
                case both
            }

            private let kind: Kind

            private init(_ kind: Kind) {
                self.kind = kind
            }

            /// The name of the policy, as Inworld's package spells it.
            public var description: String { kind.rawValue }

            /// Keep the main speaker, and remove other voices with the noise.
            ///
            /// As Inworld describes it, when two people talk at once, the model keeps the louder voice
            /// and removes one that is a few decibels quieter,
            /// and it usually keeps both voices when their levels are similar.
            public static let foreground = Policy(.foreground)

            /// Keep everyone who talks.
            public static let both = Policy(.both)

            /// The policies for speech, in the order of their rows in the checkpoint. The first is the default.
            static let speech = [foreground, both]
        }

        /// A reason for which the model is unavailable.
        ///
        /// More reasons can be added in future minor releases, so compare values rather than switching exhaustively.
        public struct UnavailableReason: Sendable, Hashable, CustomStringConvertible {
            /// A description of the reason.
            public let description: String

            private init(_ description: String) {
                self.description = description
            }

            /// The checkpoint file is not installed.
            /// Install it with ``InworldSoundIsolationModel/assetInstallationRequest()``.
            public static let assetsNotInstalled = UnavailableReason("assetsNotInstalled")

            /// An installation of the checkpoint file is running.
            public static let assetsInstalling = UnavailableReason("assetsInstalling")

            /// The device is not a Mac or an iOS device with Apple silicon, which MLX needs.
            public static let unsupportedHardware = UnavailableReason("unsupportedHardware")
        }

        /// The source of the checkpoint file.
        public let assets: Assets

        /// Whose voice the model keeps, or `nil` for the checkpoint's default.
        ///
        /// The default of version 1.5 is ``Policy/foreground``.
        public let policy: Policy?

        let checkpoint: InworldCheckpoint
        let store: InworldAssetStore

        /// Creates a model without loading weights, and without file system or network access.
        ///
        /// A checkpoint with a choice of ``Policy`` keeps the main speaker.
        ///
        /// - Parameter assets: The source of the checkpoint file.
        public init(assets: Assets = .builtIn) {
            self.init(assets: assets, policy: nil, checkpoint: Self.checkpoint(for: assets), store: .shared)
        }

        /// Creates a model that keeps the voices of a policy,
        /// without loading weights, and without file system or network access.
        ///
        /// The checkpoint must have the policy.
        /// ``Assets/builtIn``, version 1, has none.
        /// With it, ``assetInstallationRequest()`` and isolation throw a ``SoundIsolationError``
        /// with kind ``SoundIsolationError/Kind/unsupportedConfiguration``.
        /// For a file that the app supplies, isolation reads the policies from the file.
        ///
        /// - Parameters:
        ///   - assets: The source of the checkpoint file.
        ///   - policy: Whose voice to keep.
        // Without the attribute, `InworldSoundIsolationModel.init` is ambiguous in code that uses it as a function.
        @_disfavoredOverload
        public init(assets: Assets, policy: Policy) {
            self.init(assets: assets, policy: policy, checkpoint: Self.checkpoint(for: assets), store: .shared)
        }

        private static func checkpoint(for assets: Assets) -> InworldCheckpoint {
            switch assets.storage {
            case .release(let release): release.checkpoint
            case .file: .offline
            }
        }

        /// Creates a model with a specific checkpoint and store, for tests.
        init(
            assets: Assets = .builtIn,
            policy: Policy? = nil,
            checkpoint: InworldCheckpoint,
            store: InworldAssetStore
        ) {
            self.assets = assets
            self.policy = policy
            self.checkpoint = checkpoint
            self.store = store
        }

        /// Voice only, natively mono at 48 kHz for a built-in checkpoint, with automatic resampling and channel policy.
        public var capabilities: SoundIsolationCapabilities {
            let isFile = if case .file = assets.storage { true } else { false }
            return SoundIsolationCapabilities(
                sounds: [.voice],
                nativeSampleRates: isFile ? .runtimeDetermined : .fixed(48_000),
                nativeChannels: .exact(1),
                resamplesOtherSampleRates: true,
                supportsChannelPolicy: true
            )
        }

        /// The attribution and license of the model, for an app to show.
        ///
        /// The text names the version of a built-in checkpoint.
        /// For a file that the app supplies, it names no version, because the model has not read the file.
        public var attribution: String {
            let (name, link) =
                switch assets.storage {
                case .release(let release):
                    ("Inworld Voice Isolator (\(release.name))", "https://huggingface.co/\(checkpoint.repository)")
                case .file:
                    ("Inworld Voice Isolator", "https://github.com/inworld-ai/voice-isolator")
                }
            return """
                \(name). Copyright 2026 Inworld AI. \
                Licensed under the Apache License, Version 2.0. \
                \(link)
                """
        }

        /// The number of bytes that the request from ``assetInstallationRequest()`` downloads
        /// when the checkpoint is not in the cache.
        public var assetByteCount: Int64 { checkpoint.size }

        /// The location of the checkpoint file, whether or not the file is there.
        var file: URL {
            switch assets.storage {
            case .release: store.fileURL(for: checkpoint)
            case .file(let url): url
            }
        }

        /// The error for a policy that the checkpoint does not have.
        static func unsupportedPolicy(_ policy: Policy) -> SoundIsolationError {
            .unsupportedConfiguration(
                "The Inworld checkpoint has no policy named \(policy). Version 1.5 has the policies foreground and both."
            )
        }

        /// Checks the policy against a built-in checkpoint, whose policies are known without its file.
        private func validatePolicy() throws {
            guard let policy, case .release(let release) = assets.storage else { return }
            guard release.policies.contains(policy) else { throw Self.unsupportedPolicy(policy) }
        }

        /// What is wrong with the location of a file that the app supplies.
        private var missingFileDescription: String {
            file.isFileURL
                ? "The Inworld checkpoint is not at \(file.path)."
                : "The location of the Inworld checkpoint, \(file.absoluteString), is not a file URL."
        }

        /// Whether the device can run the model and the checkpoint file is installed.
        ///
        /// The check uses no network and computes no digest.
        /// It does not check the ``policy``.
        /// For a built-in checkpoint, it reads the small record of the verification
        /// and the attributes of the checkpoint file.
        /// One such read took about 0.07 milliseconds on an Apple M4 Max on 2026-11-24,
        /// so the property is synchronous, as the availability of the other models is.
        ///
        /// A location for ``Assets/file(_:)`` that is not a file URL reads as not installed.
        public var availability: Availability<UnavailableReason> {
            #if arch(arm64)
                switch assets.storage {
                case .release:
                    // A verified file is usable while an installation runs, so the installation is only a reason.
                    // It is read first: an installation that ends between the two reads leaves a verified file.
                    let isInstalling = store.isInstalling(checkpoint)
                    if store.status(of: checkpoint) == .installed { return .available }
                    return .unavailable(isInstalling ? .assetsInstalling : .assetsNotInstalled)
                case .file(let url):
                    // MLX loads from a file URL only, and it stops the program for another URL.
                    return url.isFileURL && InworldAssetStore.fileIdentity(url) != nil
                        ? .available : .unavailable(.assetsNotInstalled)
                }
            #else
                return .unavailable(.unsupportedHardware)
            #endif
        }

        /// Returns a request for the checkpoint file, or `nil` when the file is installed.
        ///
        /// This method downloads nothing.
        /// The request's ``AssetInstallationRequest/downloadAndInstall()`` downloads the file and verifies it.
        /// A valid file that is already in the Hugging Face cache is verified and not downloaded again.
        /// A cached file with a confirmed size or digest mismatch is removed,
        /// with the checkpoint's blob if that also fails the check, and downloaded again in the same call,
        /// unless another process has replaced it in the meantime; that file is then verified and used.
        /// A corrupt blob without an entry for the file is also removed and downloaded again.
        /// Requests that run at the same time share one download.
        ///
        /// Some failures need a second call.
        /// When a download fails verification, or another process leaves a corrupt blob
        /// while installation waits for it, installation removes the file and throws, and the next call downloads it.
        /// When the cached file fails verification while another process holds the cache's lock for it,
        /// or the file changes while it is verified, installation throws at once and removes nothing.
        ///
        /// When the file is absent and another process is downloading it,
        /// installation waits for that process, without a time limit, until it finishes or the task is cancelled.
        ///
        /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/unavailableModel``
        ///   when the device cannot run the model,
        ///   ``SoundIsolationError/Kind/unsupportedConfiguration``
        ///   when the built-in checkpoint does not have the ``policy``,
        ///   or ``SoundIsolationError/Kind/assetsUnavailable`` when the file that the app supplies is absent.
        public func assetInstallationRequest() async throws -> AssetInstallationRequest? {
            try validatePolicy()
            switch availability {
            case .available:
                return nil
            case .unavailable(let reason) where reason == .unsupportedHardware:
                throw SoundIsolationError.unavailableModel("The Inworld model needs Apple silicon.")
            case .unavailable:
                break
            }
            guard case .release = assets.storage else {
                throw SoundIsolationError.assetsUnavailable(missingFileDescription)
            }
            let checkpoint = checkpoint
            let store = store
            // The request owns its progress object, which follows the shared installation.
            let mirror = MirroredProgress(following: store.progress(for: checkpoint))
            return AssetInstallationRequest(progress: mirror.progress) {
                try await store.install(checkpoint)
                withExtendedLifetime(mirror) {}
            }
        }

        /// Makes an executor that takes one channel at 48 kHz.
        ///
        /// The method loads the weights, which takes about 0.1 seconds, unless an open stream has them.
        /// It never downloads.
        ///
        /// - Parameter request: The sound to isolate and the format of the input.
        /// - Throws: A ``SoundIsolationError`` with kind ``SoundIsolationError/Kind/assetsUnavailable``
        ///   when the checkpoint file is not installed, ``SoundIsolationError/Kind/unavailableModel``
        ///   when the device cannot run the model, ``SoundIsolationError/Kind/unsupportedSound``
        ///   when the model does not isolate the sound, ``SoundIsolationError/Kind/unsupportedConfiguration``
        ///   when the checkpoint does not have the ``policy``, or ``SoundIsolationError/Kind/unsupportedCheckpoint``
        ///   when the file is not an offline checkpoint that the package implements.
        public func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
            try await makeExecutor(for: request, afterVerifyIdentity: nil, evaluate: nil)
        }

        /// Internal entry point with test hooks for verified-identity swap and tensor evaluation errors.
        func makeExecutor(
            for request: SoundIsolationRequest,
            afterVerifyIdentity: (@Sendable () -> Void)? = nil,
            evaluate: InworldRuntime.TensorEvaluator? = nil
        ) async throws -> any SoundIsolationExecutor {
            // The isolator checks the request before it asks; a direct caller may not.
            try request.validate(for: capabilities)
            try validatePolicy()
            let expectedIdentity: InworldAssetStore.FileIdentity?
            #if arch(arm64)
                switch assets.storage {
                case .release:
                    // An installation removes the record of the verification before it changes the file.
                    guard let identity = store.verifiedIdentity(of: checkpoint) else {
                        throw SoundIsolationError.assetsUnavailable(
                            "The Inworld checkpoint is not installed. Install it with assetInstallationRequest()."
                        )
                    }
                    expectedIdentity = identity
                case .file(let url):
                    guard url.isFileURL, InworldAssetStore.fileIdentity(url) != nil else {
                        throw SoundIsolationError.assetsUnavailable(missingFileDescription)
                    }
                    expectedIdentity = nil
                }
            #else
                throw SoundIsolationError.unavailableModel("The Inworld model needs Apple silicon.")
            #endif
            afterVerifyIdentity?()
            try Task.checkCancellation()
            do {
                let runtime = try await InworldRuntime.shared(
                    contentsOf: file,
                    expectedIdentity: expectedIdentity,
                    evaluate: evaluate
                )
                if let policy, !runtime.policies.contains(policy) { throw Self.unsupportedPolicy(policy) }
                return InworldSoundIsolationExecutor(runtime: runtime, policy: policy)
            } catch {
                throw isolationError(error)
            }
        }
    }

    /// Runs the windows of one stream through a loaded checkpoint.
    ///
    /// A call suspends while the runtime renders a window, and an actor lets another call start then.
    /// The executor makes a call wait until the call in progress returns,
    /// so overlapping calls run one at a time, and no window is rendered twice.
    /// Calls that wait start in the order in which they reached the executor.
    ///
    /// A call that throws leaves the executor as it was before the call,
    /// so the caller can give the same input again.
    /// A call that is cancelled while it waits leaves the queue and throws `CancellationError`.
    /// A call that is cancelled between two windows discards the windows that it rendered and throws.
    actor InworldSoundIsolationExecutor: SoundIsolationExecutor {
        nonisolated let sampleRate: Double
        nonisolated let channelCount = 1
        /// The output is on the input's timeline; the windows delay its delivery, not its position.
        nonisolated let latency = 0
        private let runtime: InworldRuntime
        private let policy: InworldSoundIsolationModel.Policy?
        private var assembler: InworldWindowAssembler
        private var isFinished = false
        /// The queue of calls, which admits one call at a time.
        nonisolated let admission = Admission()

        init(runtime: InworldRuntime, policy: InworldSoundIsolationModel.Policy? = nil) {
            self.runtime = runtime
            self.policy = policy
            sampleRate = Double(runtime.sampleRate)
            assembler = InworldWindowAssembler(chunk: runtime.chunk, overlap: runtime.overlap)
        }

        /// Collects the input and renders each window that is complete.
        func process(_ input: AudioSamples) async throws -> AudioSamples {
            guard input.channelCount == 1 else {
                throw SoundIsolationError.invalidAudio(
                    "The Inworld executor takes one channel, and the input has \(input.channelCount)."
                )
            }
            let samples = input.channels[0]
            guard samples.allSatisfy(\.isFinite) else {
                throw SoundIsolationError.invalidAudio("The audio contains NaN or infinite samples.")
            }
            try await admission.enter()
            defer { admission.leave() }
            guard !isFinished else {
                throw SoundIsolationError.invalidState("The Inworld executor already finished.")
            }
            // The assembler is a value, so a copy is the state to return to.
            let before = assembler
            do {
                try Task.checkCancellation()
                assembler.append(samples)
                var ready: [Float] = []
                while let window = assembler.nextWindow() {
                    try Task.checkCancellation()
                    let voice = try await runtime.render(window, policy: policy)
                    try Task.checkCancellation()
                    ready += assembler.accept(voice)
                }
                return AudioSamples(equalChannels: [ready])
            } catch {
                assembler = before
                throw error
            }
        }

        /// Renders the window that ends at the end of the stream.
        func finish() async throws -> AudioSamples {
            try await admission.enter()
            defer { admission.leave() }
            guard !isFinished else {
                throw SoundIsolationError.invalidState("The Inworld executor already finished.")
            }
            try Task.checkCancellation()
            var voice: [Float]?
            if let window = assembler.lastWindow() {
                voice = try await runtime.render(window, policy: policy)
                try Task.checkCancellation()
            }
            await runtime.releaseBuffers()
            try Task.checkCancellation()
            isFinished = true
            let ready = assembler.finish(voice)
            return AudioSamples(equalChannels: [ready])
        }

        /// A queue that admits one call at a time, in the order in which the calls arrive.
        ///
        /// A mutex guards the queue, so that a cancellation handler can remove a call from it
        /// without the actor.
        /// Each continuation leaves the queue under the mutex, so it has one owner,
        /// and it is resumed after the mutex is released.
        final class Admission: Sendable {
            private typealias Waiter = CheckedContinuation<Void, any Error>

            private struct State {
                var isBusy = false
                var waiting: [(id: UUID, waiter: Waiter)] = []
            }

            private let state = Mutex(State())

            /// The number of calls that wait for the call in progress.
            var waitingCount: Int { state.withLock { $0.waiting.count } }

            /// Waits until the calls that arrived earlier have left.
            ///
            /// - Throws: `CancellationError` when the task is cancelled before the call is admitted.
            func enter() async throws {
                let id = UUID()
                try await withTaskCancellationHandler {
                    try await withCheckedThrowingContinuation { (waiter: Waiter) in
                        let admitted: Result<Void, any Error>? = state.withLock { state in
                            // The handler sets the flag before it runs,
                            // so a call that it did not find in the queue sees the flag.
                            if Task.isCancelled { return .failure(CancellationError()) }
                            guard state.isBusy else {
                                state.isBusy = true
                                return .success(())
                            }
                            state.waiting.append((id, waiter))
                            return nil
                        }
                        if let admitted { waiter.resume(with: admitted) }
                    }
                } onCancel: {
                    let waiter = state.withLock { state -> Waiter? in
                        guard let index = state.waiting.firstIndex(where: { $0.id == id }) else { return nil }
                        return state.waiting.remove(at: index).waiter
                    }
                    waiter?.resume(throwing: CancellationError())
                }
            }

            /// Admits the next call, or marks the queue as free.
            func leave() {
                let next = state.withLock { state -> Waiter? in
                    guard !state.waiting.isEmpty else {
                        state.isBusy = false
                        return nil
                    }
                    return state.waiting.removeFirst().waiter
                }
                next?.resume()
            }
        }
    }
#endif
