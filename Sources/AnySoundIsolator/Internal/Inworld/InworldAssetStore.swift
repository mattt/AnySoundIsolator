// This file is adapted from Inworld Voice Isolator (https://github.com/inworld-ai/voice-isolator),
// Copyright 2026 Inworld AI, licensed under the Apache License, Version 2.0.
// It adapts the entry `voice-isolator-v1` in `src/inworld/voice_isolation/registry.py`.
// This file was changed from the original:
// only the repository, revision, file name, size, and SHA-256 digest are copied;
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
        /// The values are those that `registry.py` in Inworld's package records.
        static let offline = InworldCheckpoint(
            repository: "inworld/voice-isolator",
            revision: "9b0285b3fe8403aa8e2f1dbb2165a80a4294c970",
            path: "denoiser.safetensors",
            size: 256_260_128,
            sha256: "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53"
        )
    }

    /// Locates, checks, and installs a checkpoint in the Hugging Face cache.
    ///
    /// The store follows AnySpeechRecognizer's `ModelAssetStore`.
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
        /// Cache-free client used to download to a verified private file and replace corrupt shared cache entries.
        private let directClient: HubClient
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
            directClient = HubClient(session: session, host: host, tokenProvider: .none, cache: nil)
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
        /// If an existing cached file fails verification with a confirmed size or digest mismatch,
        /// the same installation downloads a verified replacement into a private temporary file and
        /// publishes it to the cache, so a fresh store or CLI invocation recovers in one run.
        ///
        /// - Returns: The location of the file in the cache.
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)``, a download error,
        ///   a file system error, or `CancellationError`.
        @discardableResult
        func install(
            _ checkpoint: InworldCheckpoint,
            blobLockTimeout: Duration = .seconds(2),
            beforePublishing: (@Sendable () async -> Void)? = nil,
            onExistingBlobHashBlock: (@Sendable () -> Void)? = nil
        ) async throws -> URL {
            let installation = installation(for: checkpoint)
            return try await installation.work.value { [self] in
                let file = fileURL(for: checkpoint)
                let progress = installation.progress
                if status(of: checkpoint) == .installed {
                    progress.completedUnitCount = checkpoint.size
                    return file
                }
                excludePackageCacheFromBackup()
                let marker = markerURL(for: checkpoint)
                try? FileManager.default.removeItem(at: marker)
                progress.completedUnitCount = 0

                var rejectedSnapshotIdentity: FileIdentity?
                let initialIdentity = try await files.run {
                    try Self.lookupRegularFileIdentity(file)
                }
                if initialIdentity != nil {
                    // Verify an already-cached file without a network request; repair a confirmed mismatch below.
                    let outcome = try await files.run { [self] in
                        let outcome = try verifyCachedFile(checkpoint)
                        switch outcome {
                        case .valid(let identity):
                            try recordMarker(for: checkpoint, identity: identity)
                        case .mismatch(_, let identity):
                            discardBlob(referencedBy: file, of: checkpoint, rejectedIdentity: identity)
                        }
                        return outcome
                    }
                    switch outcome {
                    case .valid:
                        progress.completedUnitCount = checkpoint.size
                        return file
                    case .mismatch(_, let identity):
                        rejectedSnapshotIdentity = identity
                    }
                }

                // Cache miss, broken symlink, or confirmed mismatch: download to a private temporary file
                // and verify before modifying the shared Hugging Face cache.
                let tempURL = FileManager.default.temporaryDirectory
                    .appending(path: "AnySoundIsolator-download-\(UUID().uuidString).tmp")
                defer { try? FileManager.default.removeItem(at: tempURL) }
                do {
                    _ = try await directClient.downloadFile(
                        at: checkpoint.path,
                        from: Self.repo(checkpoint),
                        to: tempURL,
                        kind: .model,
                        revision: checkpoint.revision,
                        progress: progress
                    )
                } catch let error as URLError where error.code == .cancelled && Task.isCancelled {
                    throw CancellationError()
                }
                try Task.checkCancellation()
                try await files.run {
                    _ = try Self.verifyFile(at: tempURL, against: checkpoint)
                }
                try Task.checkCancellation()

                if let beforePublishing {
                    await beforePublishing()
                }
                try Task.checkCancellation()

                // Recheck the snapshot entry before publishing: if another writer repaired or created it
                // while we were downloading, verify and reuse a valid entry rather than replacing it.
                let currentSnapshotIdentity = try await files.run {
                    try Self.lookupRegularFileIdentity(file)
                }
                if let currentSnapshotIdentity, currentSnapshotIdentity != rejectedSnapshotIdentity {
                    let reusedValid = try await files.run { [self] in
                        switch try verifyCachedFile(checkpoint) {
                        case .valid(let verifiedIdentity):
                            try recordMarker(for: checkpoint, identity: verifiedIdentity)
                            return true
                        case .mismatch(_, let identity):
                            discardBlob(referencedBy: file, of: checkpoint, rejectedIdentity: identity)
                            return false
                        }
                    }
                    if reusedValid {
                        progress.completedUnitCount = checkpoint.size
                        return file
                    }
                }
                try Task.checkCancellation()

                // If a corrupt blob already occupies `blobs/<sha256>`, remove it under the blob lock only after
                // confirming a size or digest mismatch and rechecking its identity. Stop before publication if the
                // lock stays busy, lookup fails for a non-ENOENT reason, verification fails, or removal fails.
                let expectedBlob = blobURL(for: checkpoint)
                if try Self.lookupRegularFileIdentity(expectedBlob) != nil {
                    let deadline = ContinuousClock.now + blobLockTimeout
                    var finishedBlobCheck = false
                    while !finishedBlobCheck {
                        try Task.checkCancellation()
                        finishedBlobCheck = try await files.run { [self] in
                            try Task.checkCancellation()
                            let lockFD: Int32
                            switch try Self.tryAcquireCacheLockThrowing(for: expectedBlob, in: cache) {
                            case .acquired(let fd):
                                lockFD = fd
                            case .busy:
                                return false
                            }
                            defer {
                                flock(lockFD, LOCK_UN)
                                close(lockFD)
                            }
                            guard try Self.lookupRegularFileIdentity(expectedBlob) != nil else { return true }
                            switch try Self.checkFile(
                                at: expectedBlob,
                                against: checkpoint,
                                onBlock: onExistingBlobHashBlock
                            ) {
                            case .valid:
                                return true
                            case .mismatch(_, let rejectedIdentity):
                                guard let currentIdentity = try Self.lookupRegularFileIdentity(expectedBlob) else {
                                    return true
                                }
                                guard currentIdentity == rejectedIdentity else {
                                    throw SoundIsolationError.assetVerificationFailed(
                                        "The cached blob for \(checkpoint.path) changed while it was verified."
                                    )
                                }
                                try FileManager.default.removeItem(at: expectedBlob)
                                return true
                            }
                        }
                        if !finishedBlobCheck {
                            if ContinuousClock.now >= deadline {
                                throw SoundIsolationError.assetVerificationFailed(
                                    "Could not acquire the cache lock for \(checkpoint.path) before publishing."
                                )
                            }
                            try await Task.sleep(for: .milliseconds(25))
                        }
                    }
                }
                try Task.checkCancellation()
                try await cache.storeFile(
                    at: tempURL,
                    repo: Self.repo(checkpoint),
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: checkpoint.sha256
                )
                try Task.checkCancellation()
                try await verifyAndRecord(checkpoint)
                progress.completedUnitCount = checkpoint.size
                return file
            }
        }

        /// Outcome of verifying a file against a pinned checkpoint.
        private enum VerificationOutcome: Sendable {
            case valid(FileIdentity)
            case mismatch(reason: String, identity: FileIdentity)
        }

        /// Verifies the file in the cache and writes its verification marker,
        /// on the store's file queue.
        ///
        /// The digest reads the whole file, which takes about 90 ms on an M4 Max when the file is in memory,
        /// so it runs on a dispatch queue and not on the caller's actor or Swift's cooperative pool.
        /// It runs in the caller's task and checks for cancellation before each block.
        ///
        /// - Throws: ``SoundIsolationError/assetVerificationFailed(_:)``, a file system error,
        ///   or `CancellationError`.
        func verifyAndRecord(
            _ checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil,
            beforeDiscard: (@Sendable () -> Void)? = nil
        ) async throws {
            try await files.run { [self] in
                // Verify the pinned location, not the returned one,
                // so that a response for another commit cannot satisfy the checkpoint.
                let file = fileURL(for: checkpoint)
                switch try verifyCachedFile(checkpoint, afterFirstCheck: afterFirstCheck) {
                case .valid(let identity):
                    try recordMarker(for: checkpoint, identity: identity)
                case .mismatch(let reason, let identity):
                    beforeDiscard?()
                    discardBlob(referencedBy: file, of: checkpoint, rejectedIdentity: identity)
                    throw SoundIsolationError.assetVerificationFailed(
                        "The model file \(checkpoint.path) failed verification: \(reason)"
                    )
                }
            }
        }

        private func recordMarker(for checkpoint: InworldCheckpoint, identity: FileIdentity) throws {
            try FileManager.default.createDirectory(at: markerDirectory, withIntermediateDirectories: true)
            let record = VerificationMarker(
                checkpoint: checkpoint,
                file: fileURL(for: checkpoint).standardizedFileURL.path,
                identity: identity
            )
            try JSONEncoder().encode(record).write(to: markerURL(for: checkpoint), options: .atomic)
        }

        /// Verifies a standalone file's size and SHA-256 digest against `checkpoint`.
        private static func verifyFile(at file: URL, against checkpoint: InworldCheckpoint) throws -> FileIdentity {
            switch try checkFile(at: file, against: checkpoint) {
            case .valid(let identity):
                return identity
            case .mismatch(let reason, _):
                throw SoundIsolationError.assetVerificationFailed(
                    "The model file \(checkpoint.path) failed verification: \(reason)"
                )
            }
        }

        /// Checks a regular file's size and SHA-256 digest against `checkpoint` using the shared
        /// non-blocking regular-file open and bounded read with EOF probe.
        ///
        /// Propagates `CancellationError` and file-reading errors, and throws `.assetVerificationFailed`
        /// when the file is absent, not regular, grows, or changes during hashing, returning `.mismatch` only
        /// for a confirmed size or digest mismatch.
        private static func checkFile(
            at file: URL,
            against checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil,
            onBlock: (@Sendable () -> Void)? = nil
        ) throws -> VerificationOutcome {
            do {
                return try withOpenRegularFile(at: file) { fd, identity in
                    guard identity.size == checkpoint.size else {
                        return .mismatch(
                            reason: "expected \(checkpoint.size) bytes, received \(identity.size) bytes.",
                            identity: identity
                        )
                    }
                    afterFirstCheck?()
                    var hasher = SHA256()
                    let totalRead = try readBounded(
                        descriptor: fd,
                        expectedSize: checkpoint.size,
                        chunkSize: 1 << 20,
                        url: file
                    ) { chunk in
                        hasher.update(bufferPointer: chunk)
                        onBlock?()
                    }
                    guard totalRead == checkpoint.size,
                        Self.fileIdentity(descriptor: fd) == identity,
                        Self.fileIdentity(file) == identity
                    else {
                        throw SoundIsolationError.assetVerificationFailed(
                            "The model file \(checkpoint.path) changed while it was verified."
                        )
                    }
                    let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                    guard digest == checkpoint.sha256 else {
                        return .mismatch(
                            reason: "expected SHA-256 \(checkpoint.sha256), received \(digest).",
                            identity: identity
                        )
                    }
                    return .valid(identity)
                }
            } catch let error as POSIXError where error.code == .ENOENT {
                throw SoundIsolationError.assetVerificationFailed(
                    "The model file \(checkpoint.path) is not in the cache at the pinned revision."
                )
            }
        }

        /// Checks the size and the SHA-256 digest of the file in the cache.
        ///
        /// The identity comes from the open file that is hashed, before and after the digest,
        /// and the location must still name that file afterward.
        /// A file that changes during the check throws without classifying as a confirmed mismatch.
        private func verifyCachedFile(
            _ checkpoint: InworldCheckpoint,
            afterFirstCheck: (@Sendable () -> Void)? = nil
        ) throws -> VerificationOutcome {
            try Self.checkFile(at: fileURL(for: checkpoint), against: checkpoint, afterFirstCheck: afterFirstCheck)
        }

        /// The cache-relative (unresolved) blob path for a checkpoint's expected SHA-256 digest.
        ///
        /// Passing this unresolved path to `HubCache.lockPath(for:)` ensures the lock stays under
        /// `<cacheDirectory>/.locks/...` even when `cacheDirectory` itself contains a symbolic link.
        func blobURL(for checkpoint: InworldCheckpoint) -> URL {
            cache.blobsDirectory(repo: Self.repo(checkpoint), kind: .model)
                .appendingPathComponent(checkpoint.sha256)
        }

        /// Removes a corrupt blob at `blobs/<checkpoint.sha256>` under the Hugging Face cache's blob lock,
        /// leaving shared snapshot entries untouched because `HubCache` replaces snapshots outside any lock.
        private func discardBlob(
            referencedBy file: URL,
            of checkpoint: InworldCheckpoint,
            rejectedIdentity: FileIdentity
        ) {
            let resolvedBlobs = cache.blobsDirectory(repo: Self.repo(checkpoint), kind: .model)
                .resolvingSymlinksInPath()
            let resolvedTarget = file.resolvingSymlinksInPath()
            guard resolvedTarget.deletingLastPathComponent().path == resolvedBlobs.path,
                resolvedTarget.lastPathComponent == checkpoint.sha256
            else {
                return
            }
            let unResolvedBlob = blobURL(for: checkpoint)
            guard let lockFD = Self.tryAcquireCacheLock(for: unResolvedBlob, in: cache) else {
                // Another cache writer currently holds the blob lock; leave it untouched.
                return
            }
            defer {
                flock(lockFD, LOCK_UN)
                close(lockFD)
            }
            // Re-check blob identity under the lock so a replacement written before lock acquisition is kept.
            guard Self.fileIdentity(unResolvedBlob) == rejectedIdentity else { return }
            try? FileManager.default.removeItem(at: unResolvedBlob)
        }

        /// Result of a non-blocking exclusive cache-lock attempt.
        private enum CacheLockAttempt {
            case acquired(Int32)
            case busy
        }

        /// Attempts a non-blocking exclusive `flock` on the Hugging Face cache's `.locks` file for `path`,
        /// distinguishing lock contention (`.busy`) from directory or open errors (thrown).
        private static func tryAcquireCacheLockThrowing(for path: URL, in cache: HubCache) throws -> CacheLockAttempt {
            let lockFile = cache.lockPath(for: path).appendingPathExtension("lock")
            try FileManager.default.createDirectory(
                at: lockFile.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let fd = open(lockFile.path, O_CREAT | O_RDWR, 0o644)
            guard fd >= 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            if flock(fd, LOCK_EX | LOCK_NB) == 0 {
                return .acquired(fd)
            }
            let code = errno
            close(fd)
            if code == EWOULDBLOCK || code == EAGAIN {
                return .busy
            }
            throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }

        /// Acquires a non-blocking exclusive `flock` on the Hugging Face cache's `.locks` file for `path`.
        /// Returns the open lock descriptor on success, or `nil` when contended or unavailable.
        static func tryAcquireCacheLock(for path: URL, in cache: HubCache) -> Int32? {
            guard case .acquired(let fd) = try? tryAcquireCacheLockThrowing(for: path, in: cache) else {
                return nil
            }
            return fd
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

        /// Returns the identity of the regular file at `url`, `nil` only for `ENOENT` (missing path or broken link),
        /// and throws for any other `stat` error or non-regular file type.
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
