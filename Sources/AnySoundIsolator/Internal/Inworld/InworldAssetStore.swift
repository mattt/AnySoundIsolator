// This file is adapted from Inworld Voice Isolator (https://github.com/inworld-ai/voice-isolator),
// Copyright 2026 Inworld AI, licensed under the Apache License, Version 2.0.
// It adapts the entries `voice-isolator-v1` and `voice-isolator-v1.5` in `src/inworld/voice_isolation/registry.py`.
// This file was changed from the original:
// only the repository, revision, file name, and SHA-256 digest are copied;
// the sizes are those that Hugging Face reports for the files;
// the code that downloads and verifies the file is new.
// See the NOTICE file.

#if MLX
    import CryptoKit
    import Darwin
    import Foundation
    import HuggingFace
    import Synchronization

    /// A checkpoint file on Hugging Face, pinned to a revision, a size, and a SHA-256 digest.
    struct InworldCheckpoint: Sendable, Hashable, Codable {
        /// The Hugging Face repository, as an owner and a name.
        var repository: String
        /// The commit that pins the file.
        var revision: String
        /// The path of the file in the repository.
        var path: String
        /// The size of the file in bytes.
        var size: Int64
        /// The lowercase hexadecimal SHA-256 digest of the file.
        var sha256: String

        /// `voice-isolator-v1`, the offline checkpoint, with 8-second windows that overlap by 2 seconds.
        ///
        /// The size is the one that Hugging Face reports.
        /// The other values are those that `registry.py` in Inworld's package records.
        static let offline = InworldCheckpoint(
            repository: "inworld/voice-isolator",
            revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
            path: "denoiser.safetensors",
            size: 256_260_128,
            sha256: "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53"
        )

        /// `voice-isolator-v1.5`, the offline checkpoint with a choice of voices, with the same windows.
        ///
        /// About half of the file is for sung vocals, which the package does not run.
        static let offlineV1_5 = InworldCheckpoint(
            repository: "inworld/voice-isolator-v1.5",
            revision: "050a26bd6e837e264cdb59c79eeb1c588beea74b",
            path: "denoiser.safetensors",
            size: 523_727_752,
            sha256: "1cd585365e4a1666c8ea6b016eaabf083bba4bf580ba97ef1f44965e0c890744"
        )
    }

    /// A release of Inworld's offline model that the package can download.
    enum InworldRelease: Sendable, Hashable {
        case v1
        case v1_5

        /// The name of the release in Inworld's `registry.py`.
        var name: String {
            switch self {
            case .v1: "voice-isolator-v1"
            case .v1_5: "voice-isolator-v1.5"
            }
        }

        var checkpoint: InworldCheckpoint {
            switch self {
            case .v1: .offline
            case .v1_5: .offlineV1_5
            }
        }

        /// The policies that the checkpoint has, or none when its one policy is fixed in its weights.
        var policies: [InworldSoundIsolationModel.Policy] {
            switch self {
            case .v1: []
            case .v1_5: InworldSoundIsolationModel.Policy.speech
            }
        }
    }

    /// Locates, checks, and installs a checkpoint in the Hugging Face cache.
    ///
    /// The store follows AnySpeechRecognizer's `ModelAssetStore` and AnySpeechSynthesizer's `CaramelAssetStore`.
    /// swift-huggingface downloads the file at the pinned revision into the cache,
    /// at `<cache>/models--<owner>--<name>/snapshots/<revision>/<path>`, and the runtime loads it in place.
    ///
    /// After the file matches its size and its SHA-256 digest,
    /// the store writes a verification marker in its own directory.
    /// The marker records the identity of the file that was hashed:
    /// its device, file number, size, and times of modification and of status change.
    /// A status check then compares the file with the marker and computes no digest,
    /// so it is fast enough to run before each stream.
    /// A file that was replaced or edited in place has another identity,
    /// reads as not installed, and is hashed again by the next installation.
    /// Callers that install the same checkpoint at the same time share one download.
    ///
    /// The store differs from those two in three ways.
    /// An installation that finds a snapshot entry with a confirmed mismatch removes it and downloads in one run.
    /// An installation that finds no entry checks the checkpoint's own blob and removes a corrupt one,
    /// because the cache links or copies a blob that exists instead of downloading the file.
    /// A file that is rejected after the download step needs a second run.
    /// The store removes a rejected file only while it holds the cache's lock for the blob,
    /// and only when the entry is still the file that failed.
    /// A lookup error other than an absent file propagates before any request.
    final class InworldAssetStore: Sendable {
        /// The local state of a checkpoint.
        enum Status: Sendable, Hashable {
            /// The file is present and recorded as verified.
            case installed
            /// The file is absent, has the wrong size, or is not verified.
            case missing
        }

        /// The record that an installation writes after the file passes verification.
        struct VerificationMarker: Sendable, Hashable, Codable {
            var checkpoint: InworldCheckpoint
            /// The location of the verified file.
            var file: String
            /// The identity of the file that was hashed,
            /// so that a file that is replaced or edited in place reads as unverified.
            var identity: FileIdentity
        }

        /// What the file system records about one state of a file's contents.
        ///
        /// A write to the file changes its times, and a new file has another number.
        /// The time of status change cannot be set back, as the time of modification can.
        struct FileIdentity: Sendable, Hashable, Codable {
            var device: Int64
            var number: UInt64
            var size: Int64
            /// The time of the last modification, in nanoseconds.
            var modified: Int64
            /// The time of the last status change, in nanoseconds.
            var changed: Int64

            init(_ info: stat) {
                device = Int64(info.st_dev)
                number = UInt64(info.st_ino)
                size = Int64(info.st_size)
                modified = Int64(info.st_mtimespec.tv_sec) * 1_000_000_000 + Int64(info.st_mtimespec.tv_nsec)
                changed = Int64(info.st_ctimespec.tv_sec) * 1_000_000_000 + Int64(info.st_ctimespec.tv_nsec)
            }
        }

        private final class Installation: Sendable {
            let work = SharedWork<URL>()
            let progress: Progress
            init(byteCount: Int64) { progress = Progress(totalUnitCount: byteCount) }
        }

        /// The store that every model uses, so that every caller in a process shares downloads.
        static let shared = InworldAssetStore()

        /// Returns the cache directory for model files.
        ///
        /// `HF_HUB_CACHE` and `HF_HOME` keep their usual meaning.
        /// A Mac app outside the sandbox shares `~/.cache/huggingface/hub` with other tools.
        /// A sandboxed app, which includes every iOS app, uses
        /// `Application Support/AnySoundIsolator/HuggingFace/hub` in its container,
        /// because the system can purge `Library/Caches` when storage is low.
        /// The store excludes that directory from backups when it installs a file.
        static func defaultCacheDirectory(
            environment: [String: String] = ProcessInfo.processInfo.environment,
            applicationSupport: URL = .applicationSupportDirectory,
            home: URL = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        ) -> URL {
            if let hubCache = environment["HF_HUB_CACHE"] {
                return URL(fileURLWithPath: NSString(string: hubCache).expandingTildeInPath)
            }
            if let hfHome = environment["HF_HOME"] {
                return URL(fileURLWithPath: NSString(string: hfHome).expandingTildeInPath).appending(path: "hub")
            }
            #if os(macOS)
                if environment["APP_SANDBOX_CONTAINER_ID"] == nil {
                    return home.appending(path: ".cache/huggingface/hub", directoryHint: .isDirectory)
                }
            #endif
            return packageCacheDirectory(applicationSupport: applicationSupport)
        }

        /// The cache directory that the package owns, for sandboxed apps.
        static func packageCacheDirectory(applicationSupport: URL = .applicationSupportDirectory) -> URL {
            applicationSupport.appending(path: "AnySoundIsolator/HuggingFace/hub", directoryHint: .isDirectory)
        }

        /// `Application Support/AnySoundIsolator/Verified`, in the app's container when the app is sandboxed.
        static var defaultMarkerDirectory: URL {
            URL.applicationSupportDirectory.appending(path: "AnySoundIsolator/Verified", directoryHint: .isDirectory)
        }

        let cache: HubCache
        let markerDirectory: URL
        private let client: HubClient
        private let installations = Mutex<[String: Installation]>([:])
        /// Runs verification, which blocks its thread.
        let files = BlockingFileWork(label: "AnySoundIsolator.InworldAssetStore")

        /// Creates a store without file system or network access.
        ///
        /// The client sends no access token, because the checkpoint is public.
        ///
        /// - Parameters:
        ///   - cacheDirectory: The Hugging Face cache that holds model files.
        ///   - markerDirectory: The directory for verification markers.
        ///   - session: The session for downloads. Tests add `URLProtocol` stubs.
        ///   - host: The Hub server.
        init(
            cacheDirectory: URL = defaultCacheDirectory(),
            markerDirectory: URL = defaultMarkerDirectory,
            session: URLSession = URLSession(configuration: .default),
            host: URL = HubClient.defaultHost
        ) {
            let cache = HubCache(cacheDirectory: cacheDirectory)
            self.cache = cache
            self.markerDirectory = markerDirectory.standardizedFileURL
            client = HubClient(session: session, host: host, tokenProvider: .none, cache: cache)
        }

        /// The location of a checkpoint's file in the cache, whether or not the file is there.
        func fileURL(for checkpoint: InworldCheckpoint) -> URL {
            cache.snapshotsDirectory(repo: Self.repo(checkpoint), kind: .model)
                .appending(path: checkpoint.revision, directoryHint: .isDirectory)
                .appending(path: checkpoint.path)
        }

        /// The verification marker of a checkpoint in this store's cache.
        ///
        /// The name includes a digest of the checkpoint and of the file's location,
        /// so different checkpoints, and caches in different directories, never share a marker.
        func markerURL(for checkpoint: InworldCheckpoint) -> URL {
            let subject =
                "\(checkpoint.repository)\n\(checkpoint.revision)\n\(checkpoint.path)\n"
                + "\(checkpoint.size)\n\(checkpoint.sha256)\n\(fileURL(for: checkpoint).standardizedFileURL.path)"
            let digest = SHA256.hash(data: Data(subject.utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
            let name = checkpoint.repository.replacing("/", with: "--")
            return markerDirectory.appending(path: "\(name)--\(checkpoint.revision)--\(digest).json")
        }

        /// Checks the verification marker against the file's size and identity,
        /// without network access and without computing a digest.
        func status(of checkpoint: InworldCheckpoint) -> Status {
            verifiedIdentity(of: checkpoint) != nil ? .installed : .missing
        }

        /// Returns the verified identity of the file on disk when it matches the verification marker,
        /// or `nil` when the file is absent or unverified.
        func verifiedIdentity(of checkpoint: InworldCheckpoint) -> FileIdentity? {
            let file = fileURL(for: checkpoint)
            guard let data = try? Data(contentsOf: markerURL(for: checkpoint)),
                let marker = try? JSONDecoder().decode(VerificationMarker.self, from: data),
                marker.checkpoint == checkpoint, marker.file == file.standardizedFileURL.path,
                let identity = Self.fileIdentity(file), identity.size == checkpoint.size, identity == marker.identity
            else { return nil }
            return identity
        }

        /// Whether an installation of the checkpoint is running in this store.
        func isInstalling(_ checkpoint: InworldCheckpoint) -> Bool {
            installations.withLock { $0[key(for: checkpoint)]?.work.isRunning == true }
        }

        /// The byte progress of the checkpoint's current or most recent installation.
        func progress(for checkpoint: InworldCheckpoint) -> Progress {
            installation(for: checkpoint).progress
        }

        /// Downloads the file unless a valid copy is in the cache, verifies it, and records it as verified.
        ///
        /// A checkpoint that is already installed returns without network access or digest computation.
        /// A valid file that another tool put in the cache is verified and not downloaded again.
        /// A snapshot entry with a confirmed size or digest mismatch is discarded,
        /// and the same installation then downloads the file.
        /// If a writer holds the lock for the blob, the discard removes nothing;
        /// the entry is still there, so the installation sends no request and throws the mismatch at once.
        ///
        /// When the cache has a blob and no entry, it links or copies the blob and sends no request for the contents.
        /// The installation therefore checks such a blob first and removes it for a confirmed mismatch.
        ///
        /// A file that is rejected after the download step is discarded, and the installation throws.
        /// That file is a download with wrong contents, or a blob that another writer left
        /// while the installation waited for the lock.
        /// The next installation downloads the file.
        ///
        /// swift-huggingface publishes the file. When the server's `HEAD` response has an ETag,
        /// it holds the cache's lock for the blob while it checks the snapshot entry again,
        /// downloads, and links the entry. An installation that finds no entry waits for that lock,
        /// without a limit, while another process downloads the same file; cancellation ends the wait.
        /// The file is in the shared cache before the store verifies it.
        /// The store never writes a blob or an entry itself; it only removes one that failed verification.
        ///
        /// - Parameters:
        ///   - checkpoint: The file to install.
        ///   - beforeDiscard: Runs after a cached file fails verification and before it is discarded.
        ///     Tests replace it.
        ///   - beforeBlobRemoval: Runs after the check of the checkpoint's own blob and before its removal.
        ///     Tests replace it.
        /// - Returns: The location of the file in the cache.
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)``, a download error,
        ///   a file system error, or `CancellationError`.
        @discardableResult
        func install(
            _ checkpoint: InworldCheckpoint,
            beforeDiscard: (@Sendable () -> Void)? = nil,
            beforeBlobRemoval: (@Sendable () -> Void)? = nil
        ) async throws -> URL {
            let installation = installation(for: checkpoint)
            // A file that is installed needs no shared work, which would read as an installation in progress.
            if status(of: checkpoint) == .installed {
                try Task.checkCancellation()
                installation.progress.completedUnitCount = checkpoint.size
                return fileURL(for: checkpoint)
            }
            return try await installation.work.value { [self] in
                let file = fileURL(for: checkpoint)
                let progress = installation.progress
                // Another installation can finish between the check above and this work.
                if status(of: checkpoint) == .installed {
                    progress.completedUnitCount = checkpoint.size
                    return file
                }
                excludePackageCacheFromBackup()
                try? FileManager.default.removeItem(at: markerURL(for: checkpoint))
                progress.completedUnitCount = 0

                // Verify a file that is already in the cache without a request.
                // A lookup error other than an absent file ends the installation before any download.
                let isVerified = try await files.run { [self] in
                    guard try Self.lookupRegularFileIdentity(file) != nil else {
                        try discardCorruptBlobWithoutEntry(checkpoint, beforeBlobRemoval: beforeBlobRemoval)
                        return false
                    }
                    return try verify(
                        checkpoint,
                        beforeDiscard: beforeDiscard,
                        beforeBlobRemoval: beforeBlobRemoval
                    ) == nil
                }
                if isVerified {
                    progress.completedUnitCount = checkpoint.size
                    return file
                }
                try Task.checkCancellation()

                // swift-huggingface sets the total of its progress object to the size of a file that it finds,
                // so the download has an object of its own.
                let download = Progress(totalUnitCount: checkpoint.size)
                let observation = download.observe(\.completedUnitCount) { download, _ in
                    progress.completedUnitCount = min(max(download.completedUnitCount, 0), checkpoint.size)
                }
                defer { observation.invalidate() }
                do {
                    // An entry that another writer finished in the meantime returns without a download.
                    _ = try await client.downloadFile(
                        at: checkpoint.path,
                        from: Self.repo(checkpoint),
                        revision: checkpoint.revision,
                        progress: download
                    )
                } catch let error as URLError where error.code == .cancelled && Task.isCancelled {
                    throw CancellationError()
                }
                try Task.checkCancellation()
                try await verifyAndRecord(checkpoint)
                progress.completedUnitCount = checkpoint.size
                return file
            }
        }

        /// Verifies the file in the cache and writes its verification marker,
        /// on the store's file queue.
        ///
        /// The digest reads the whole file, which takes about 90 ms on an M4 Max when the file is in memory,
        /// so it runs on a dispatch queue and not on the caller's actor or Swift's cooperative pool.
        /// It runs in the caller's task and checks for cancellation before each block.
        /// A file with a confirmed size or digest mismatch is discarded.
        ///
        /// - Parameters:
        ///   - checkpoint: The checkpoint whose file is in the cache.
        ///   - afterFirstCheck: Runs after the size check and before the digest. Tests replace it.
        ///   - beforeDiscard: Runs after a confirmed mismatch and before the discard. Tests replace it.
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)``, a file system error,
        ///   or `CancellationError`.
        func verifyAndRecord(
            _ checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil,
            beforeDiscard: (@Sendable () -> Void)? = nil
        ) async throws {
            try await files.run { [self] in
                if let reason = try verify(checkpoint, afterFirstCheck: afterFirstCheck, beforeDiscard: beforeDiscard) {
                    throw SoundIsolationError.assetVerificationFailed(
                        "The model file \(checkpoint.path) failed verification: \(reason)"
                    )
                }
            }
        }

        /// Checks the file in the cache. Records a valid file, and discards a file with a confirmed mismatch.
        ///
        /// The check is of the pinned location, not of a location that a download returns,
        /// so that a response for another commit cannot satisfy the checkpoint.
        ///
        /// - Returns: `nil` when the file is valid and recorded, or the reason for a confirmed mismatch.
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)`` when the check cannot finish:
        ///   the file is absent, is not a regular file, or changes during the check.
        ///   Such a file is not discarded.
        private func verify(
            _ checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil,
            beforeDiscard: (@Sendable () -> Void)? = nil,
            beforeBlobRemoval: (@Sendable () -> Void)? = nil
        ) throws -> String? {
            let file = fileURL(for: checkpoint)
            let identity: FileIdentity
            let mismatch: String?
            do {
                (identity, mismatch) = try Self.check(file, against: checkpoint, afterFirstCheck: afterFirstCheck)
            } catch let error as POSIXError where error.code == .ENOENT {
                throw SoundIsolationError.assetVerificationFailed(
                    "The model file \(checkpoint.path) is not in the cache at the pinned revision."
                )
            }
            if let mismatch {
                beforeDiscard?()
                try discard(checkpoint, rejected: identity, beforeBlobRemoval: beforeBlobRemoval)
                return mismatch
            }
            try FileManager.default.createDirectory(at: markerDirectory, withIntermediateDirectories: true)
            let record = VerificationMarker(
                checkpoint: checkpoint,
                file: file.standardizedFileURL.path,
                identity: identity
            )
            try JSONEncoder().encode(record).write(to: markerURL(for: checkpoint), options: .atomic)
            return nil
        }

        /// Compares the size and the SHA-256 digest of a regular file with those of a checkpoint.
        ///
        /// The identity comes from the open file that is hashed, before and after the digest,
        /// and the location must still name that file afterward.
        ///
        /// - Returns: The identity of the file that was read, and the reason for a confirmed mismatch,
        ///   or `nil` for the reason when the file is valid.
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)`` when the file is not regular
        ///   or changes during the check, a `POSIXError` when it cannot be opened or read,
        ///   or `CancellationError`.
        private static func check(
            _ file: URL,
            against checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil
        ) throws -> (identity: FileIdentity, mismatch: String?) {
            try withOpenRegularFile(at: file) { descriptor, identity in
                guard identity.size == checkpoint.size else {
                    return (identity, "expected \(checkpoint.size) bytes, received \(identity.size) bytes.")
                }
                afterFirstCheck?()
                var hasher = SHA256()
                let byteCount = try readBounded(
                    descriptor: descriptor,
                    expectedSize: checkpoint.size,
                    chunkSize: 1 << 20,
                    url: file
                ) { hasher.update(bufferPointer: $0) }
                guard byteCount == checkpoint.size,
                    fileIdentity(descriptor: descriptor) == identity,
                    fileIdentity(file) == identity
                else {
                    throw SoundIsolationError.assetVerificationFailed(
                        "The model file \(checkpoint.path) changed while it was verified."
                    )
                }
                let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                guard digest == checkpoint.sha256 else {
                    return (identity, "expected SHA-256 \(checkpoint.sha256), received \(digest).")
                }
                return (identity, nil)
            }
        }

        /// The location of the checkpoint's blob in the cache, which has the name of its SHA-256 digest.
        ///
        /// The location does not resolve symbolic links, because `HubCache.lockPath(for:)` puts the lock
        /// under `<cache>/.locks` only for a location under the cache directory as it was given.
        func blobURL(for checkpoint: InworldCheckpoint) -> URL {
            cache.blobsDirectory(repo: Self.repo(checkpoint), kind: .model)
                .appendingPathComponent(checkpoint.sha256)
        }

        /// Removes the snapshot entry of a file that failed verification, and the checkpoint's own blob.
        ///
        /// The cache is shared, so the store holds the cache's lock for the blob while it removes anything.
        /// When a writer holds the lock, the store changes nothing:
        /// a blob that looks truncated can be a copy that the writer has not finished.
        /// Under the lock, the entry must still be the file that failed, so an entry that was repaired stays.
        /// A writer that does not take the lock can still replace the entry between that check and the removal;
        /// the next installation then makes the entry again.
        ///
        /// The entry can link to the blob of another file, which is good where it belongs.
        /// So the only blob that the store removes is `blobs/<sha256>`, the checkpoint's own.
        /// When the entry links to that blob, the blob is the file that failed.
        /// Otherwise the entry is a file of its own or a link to another blob.
        /// The cache makes such a copy when it cannot make a symbolic link, and it keeps a blob that exists,
        /// so a corrupt blob would come back as a copy in each installation.
        /// The store then checks the blob itself, under the same lock,
        /// and removes it only for a confirmed mismatch, when it is still the file that was read.
        /// A valid blob stays, and the next download links or copies it without a request.
        /// AnySpeechRecognizer and AnySpeechSynthesizer remove without the lock.
        ///
        /// - Throws: `CancellationError` when the task is cancelled during the check of the blob.
        ///   Nothing is removed then.
        private func discard(
            _ checkpoint: InworldCheckpoint,
            rejected: FileIdentity,
            beforeBlobRemoval: (@Sendable () -> Void)?
        ) throws {
            let entry = fileURL(for: checkpoint)
            let blob = blobURL(for: checkpoint)
            guard let lock = Self.tryAcquireCacheLock(for: blob, in: cache) else { return }
            defer {
                flock(lock, LOCK_UN)
                close(lock)
            }
            guard Self.fileIdentity(entry) == rejected else { return }
            let target = entry.resolvingSymlinksInPath()
            let blobs = cache.blobsDirectory(repo: Self.repo(checkpoint), kind: .model).resolvingSymlinksInPath()
            if target.deletingLastPathComponent().path == blobs.path, target.lastPathComponent == checkpoint.sha256 {
                try? FileManager.default.removeItem(at: target)
            } else {
                try removeCorruptBlob(of: checkpoint, beforeBlobRemoval: beforeBlobRemoval)
            }
            try? FileManager.default.removeItem(at: entry)
        }

        /// Removes the checkpoint's own blob when it fails verification and the cache has no entry for it.
        ///
        /// When a writer holds the cache's lock for the blob, the store changes nothing.
        /// The download step then waits for that writer.
        private func discardCorruptBlobWithoutEntry(
            _ checkpoint: InworldCheckpoint,
            beforeBlobRemoval: (@Sendable () -> Void)?
        ) throws {
            let blob = blobURL(for: checkpoint)
            // Without a blob there is nothing to check, so the cache gets no lock file.
            guard Self.fileIdentity(blob) != nil, let lock = Self.tryAcquireCacheLock(for: blob, in: cache) else {
                return
            }
            defer {
                flock(lock, LOCK_UN)
                close(lock)
            }
            try removeCorruptBlob(of: checkpoint, beforeBlobRemoval: beforeBlobRemoval)
        }

        /// Checks the checkpoint's own blob, and removes it for a confirmed mismatch
        /// when it is still the file that was read. The caller holds the cache's lock for the blob.
        ///
        /// - Throws: `CancellationError` when the task is cancelled during the check.
        private func removeCorruptBlob(
            of checkpoint: InworldCheckpoint,
            beforeBlobRemoval: (@Sendable () -> Void)?
        ) throws {
            let blob = blobURL(for: checkpoint)
            do {
                let (identity, mismatch) = try Self.check(blob, against: checkpoint)
                guard mismatch != nil else { return }
                beforeBlobRemoval?()
                if Self.fileIdentity(blob) == identity {
                    try? FileManager.default.removeItem(at: blob)
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // The blob is absent, or its check could not finish. It stays as it is.
            }
        }

        /// Takes the Hugging Face cache's lock for a location, without waiting.
        ///
        /// The lock is an exclusive `flock` on `<cache>/.locks/<location>.lock`,
        /// which swift-huggingface and `huggingface_hub` hold while they write a blob.
        ///
        /// - Returns: The open descriptor that holds the lock, or `nil` when another writer holds it
        ///   or the lock file cannot be opened. The caller unlocks and closes the descriptor.
        static func tryAcquireCacheLock(for location: URL, in cache: HubCache) -> Int32? {
            let lockFile = cache.lockPath(for: location).appendingPathExtension("lock")
            try? FileManager.default.createDirectory(
                at: lockFile.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let descriptor = open(lockFile.path, O_CREAT | O_RDWR, 0o644)
            guard descriptor >= 0 else { return nil }
            guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
                close(descriptor)
                return nil
            }
            return descriptor
        }

        /// Keeps the files in the package's own cache out of device backups.
        /// The store leaves a shared cache, which other tools manage, as it is.
        private func excludePackageCacheFromBackup() {
            var directory = Self.packageCacheDirectory()
            guard cache.cacheDirectory.standardizedFileURL == directory.standardizedFileURL else { return }
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            try? directory.setResourceValues(values)
        }

        private func key(for checkpoint: InworldCheckpoint) -> String {
            markerURL(for: checkpoint).path
        }

        private func installation(for checkpoint: InworldCheckpoint) -> Installation {
            installations.withLock { installations in
                let key = key(for: checkpoint)
                if let existing = installations[key] { return existing }
                let created = Installation(byteCount: checkpoint.size)
                installations[key] = created
                return created
            }
        }

        private static func repo(_ checkpoint: InworldCheckpoint) -> Repo.ID {
            Repo.ID(rawValue: checkpoint.repository) ?? Repo.ID(namespace: "", name: checkpoint.repository)
        }

        /// The identity of the regular file at a location, following symbolic links.
        static func fileIdentity(_ url: URL) -> FileIdentity? {
            var info = stat()
            guard stat(url.path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            return FileIdentity(info)
        }

        /// Returns the identity of the regular file at a location, following symbolic links,
        /// or `nil` when nothing is there: a missing path or a broken link (`ENOENT`).
        ///
        /// - Throws: `POSIXError` for another `stat` error, such as a directory without permission,
        ///   or ``SoundIsolationError/assetVerificationFailed(_:)`` when the location names
        ///   something other than a regular file, such as a directory.
        ///   That error reports that the check could not finish, not that the contents are wrong.
        static func lookupRegularFileIdentity(_ url: URL) throws -> FileIdentity? {
            var info = stat()
            guard stat(url.path, &info) == 0 else {
                let code = errno
                if code == ENOENT { return nil }
                throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
            }
            guard info.st_mode & S_IFMT == S_IFREG else {
                throw SoundIsolationError.assetVerificationFailed(
                    "The file \(url.lastPathComponent) is not a regular file."
                )
            }
            return FileIdentity(info)
        }

        /// The identity of an open regular file.
        static func fileIdentity(descriptor: Int32) -> FileIdentity? {
            var info = stat()
            guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return nil }
            return FileIdentity(info)
        }

        /// Opens `url` with `O_RDONLY | O_NONBLOCK`, verifies via `fstat` that the open descriptor refers to
        /// a regular file, and invokes `body` while the descriptor remains open.
        static func withOpenRegularFile<T>(
            at url: URL,
            afterOpen: (@Sendable () -> Void)? = nil,
            _ body: (Int32, FileIdentity) throws -> T
        ) throws -> T {
            try Task.checkCancellation()
            let fd = open(url.path, O_RDONLY | O_NONBLOCK)
            guard fd >= 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            defer { close(fd) }
            afterOpen?()
            guard let identity = fileIdentity(descriptor: fd) else {
                throw SoundIsolationError.assetVerificationFailed(
                    "The file \(url.lastPathComponent) is not a regular file."
                )
            }
            return try body(fd, identity)
        }

        /// Reads at most `expectedSize` bytes from `descriptor`, checking cancellation before each chunk,
        /// and probes one extra byte afterward so a growing file fails instead of reading past `expectedSize`.
        static func readBounded(
            descriptor fd: Int32,
            expectedSize: Int64,
            chunkSize: Int,
            url: URL,
            onChunk: (UnsafeRawBufferPointer) throws -> Void
        ) throws -> Int64 {
            var remaining = expectedSize
            var totalRead: Int64 = 0
            let bufferCapacity = Int(min(Int64(max(chunkSize, 1)), max(expectedSize, 1)))
            var buffer = [UInt8](repeating: 0, count: bufferCapacity)
            while remaining > 0 {
                try Task.checkCancellation()
                let toRead = Int(min(Int64(buffer.count), remaining))
                let bytesRead = buffer.withUnsafeMutableBytes { rawBuffer in
                    read(fd, rawBuffer.baseAddress, toRead)
                }
                if bytesRead < 0 {
                    if errno == EINTR { continue }
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                if bytesRead == 0 { break }
                try buffer.withUnsafeBytes { rawBuffer in
                    try onChunk(UnsafeRawBufferPointer(rebasing: rawBuffer.prefix(bytesRead)))
                }
                totalRead += Int64(bytesRead)
                remaining -= Int64(bytesRead)
            }
            if totalRead == expectedSize {
                var extraByte: UInt8 = 0
                while true {
                    let probe = read(fd, &extraByte, 1)
                    if probe < 0 && errno == EINTR { continue }
                    if probe < 0 {
                        throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                    }
                    if probe > 0 {
                        throw SoundIsolationError.assetVerificationFailed(
                            "The file \(url.lastPathComponent) grew while it was read."
                        )
                    }
                    break
                }
            }
            return totalRead
        }
    }

    /// Runs file work that blocks its thread on a serial dispatch queue.
    ///
    /// The actor's executor is the queue, so the work holds neither the caller's actor
    /// nor a thread of Swift's cooperative pool.
    /// The work runs in the caller's task, so it sees the task's cancellation,
    /// and no continuation is left waiting when the task is cancelled.
    actor BlockingFileWork {
        /// The queue that runs the work. Tests suspend it.
        nonisolated let queue: DispatchSerialQueue

        nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

        init(label: String) {
            queue = DispatchSerialQueue(label: label)
        }

        func run<T: Sendable>(_ work: @Sendable () throws -> T) throws -> T {
            try work()
        }
    }

    /// A progress object for one caller that follows the progress of a shared installation.
    ///
    /// Each caller has its own object because a `Progress` can have only one parent,
    /// and a caller can add an installation's progress to its own.
    final class MirroredProgress: Sendable {
        let progress: Progress
        private let observation: Mutex<NSKeyValueObservation?>

        init(following source: Progress) {
            let progress = Progress(totalUnitCount: source.totalUnitCount)
            self.progress = progress
            // The first call is at registration, so no change falls between a read of the count and the observation.
            observation = Mutex(
                source.observe(\.completedUnitCount, options: [.initial]) { source, _ in
                    progress.completedUnitCount = source.completedUnitCount
                }
            )
        }

        deinit {
            observation.withLock { $0?.invalidate() }
        }
    }
#endif
