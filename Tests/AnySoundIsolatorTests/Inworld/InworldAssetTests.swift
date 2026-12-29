#if MLX
    import Darwin
    import Foundation
    import HuggingFace
    import Synchronization
    import Testing

    @testable import AnySoundIsolator

    /// Tests of the checkpoint's installation with a stub server, which use no network.
    @Suite struct InworldAssetTests {
        let data = InworldFixture.bytes(70_000)

        /// Whether a location has an entry of any kind, which includes a symbolic link to nothing.
        private static func hasEntry(at url: URL) -> Bool {
            (try? FileManager.default.attributesOfItem(atPath: url.path)) != nil
        }

        @Test func installationDownloadsVerifiesAndRecordsTheFile() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let checkpoint = InworldFixture.checkpoint(for: data)
                let model = InworldSoundIsolationModel(checkpoint: checkpoint, store: store)

                #expect(model.availability == .unavailable(.assetsNotInstalled))
                #expect(!model.isAvailable)
                let request = try #require(try await model.assetInstallationRequest())
                #expect(request.progress.totalUnitCount == Int64(data.count))
                // A request does not download until the caller asks.
                #expect(server.requests.isEmpty)

                try await request.downloadAndInstall()
                #expect(server.downloadCount(of: InworldFixture.path) == 1)
                #expect(request.progress.completedUnitCount == Int64(data.count))
                #expect(try Data(contentsOf: store.fileURL(for: checkpoint)) == data)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(model.availability == .available)
                #expect(try await model.assetInstallationRequest() == nil)

                // A second installation uses the marker: no request and no digest.
                let requests = server.requests.count
                try await store.install(checkpoint)
                #expect(server.requests.count == requests)
            }
        }

        @Test func fileWithAWrongDigestIsRefusedAndRemoved() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[100] ^= 0xFF
                let server = StubModelServer(files: [InworldFixture.path: corrupt])
                let store = server.makeStore(root: root)
                let checkpoint = InworldFixture.checkpoint(for: data)
                let model = InworldSoundIsolationModel(checkpoint: checkpoint, store: store)
                let request = try #require(try await model.assetInstallationRequest())

                await #expect {
                    try await request.downloadAndInstall()
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains(InworldFixture.path)
                }
                #expect(model.availability == .unavailable(.assetsNotInstalled))
                #expect(!FileManager.default.fileExists(atPath: store.fileURL(for: checkpoint).path))

                // After the server has the right file, a new installation downloads it.
                server.setFile(InworldFixture.path, data)
                try await store.install(checkpoint)
                #expect(model.availability == .available)
            }
        }

        /// An entry that links to the valid blob of another revision fails verification.
        /// The cleanup removes the entry and leaves the other revision's blob and entry,
        /// and the next installation downloads the file.
        @Test func badSnapshotLinkDoesNotDeleteAnotherRevisionsBlob() async throws {
            try await withTemporaryDirectory { root in
                let firstData = data
                var secondData = data
                secondData[0] ^= 0xAA
                var firstCheckpoint = InworldFixture.checkpoint(for: firstData)
                firstCheckpoint.revision = String(repeating: "1", count: 40)
                var secondCheckpoint = InworldFixture.checkpoint(for: secondData)
                secondCheckpoint.revision = String(repeating: "2", count: 40)
                let server = StubModelServer(files: [InworldFixture.path: firstData])
                let store = server.makeStore(root: root)
                try await store.install(firstCheckpoint)
                let firstSnapshot = store.fileURL(for: firstCheckpoint)
                let firstBlob = firstSnapshot.resolvingSymlinksInPath()
                #expect(firstBlob.lastPathComponent == firstCheckpoint.sha256)

                // Point the second revision's snapshot at the first revision's valid blob.
                let secondSnapshot = store.fileURL(for: secondCheckpoint)
                try FileManager.default.createDirectory(
                    at: secondSnapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try FileManager.default.createSymbolicLink(at: secondSnapshot, withDestinationURL: firstBlob)

                await #expect {
                    try await store.verifyAndRecord(secondCheckpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(FileManager.default.fileExists(atPath: firstBlob.path))
                #expect(try Data(contentsOf: firstSnapshot) == firstData)
                #expect(store.status(of: firstCheckpoint) == .installed)
                #expect(store.status(of: secondCheckpoint) == .missing)
                #expect(!Self.hasEntry(at: store.fileURL(for: secondCheckpoint)))

                // The next installation downloads `secondData`.
                server.setFile(InworldFixture.path, secondData)
                try await store.install(secondCheckpoint)
                #expect(store.status(of: secondCheckpoint) == .installed)
                #expect(try Data(contentsOf: secondSnapshot) == secondData)
                #expect(try Data(contentsOf: firstSnapshot) == firstData)
                #expect(FileManager.default.fileExists(atPath: firstBlob.path))
            }
        }

        /// Cleanup holds the cache's lock for the blob and keeps an entry that was repaired,
        /// its lock file is in `.locks` even when the cache directory is a symbolic link,
        /// and it removes a corrupt blob of the checkpoint that the rejected entry does not link to.
        @Test func cleanupLeavesLockedOrReplacedFilesIntact() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let repo = Repo.ID(namespace: "example", name: "voice-isolator-test")

                // The cache directory is a symbolic link (`hub-link -> real-hub`).
                let realHub = root.appending(path: "real-hub", directoryHint: .isDirectory)
                try FileManager.default.createDirectory(at: realHub, withIntermediateDirectories: true)
                let symlinkHub = root.appending(path: "hub-link")
                try FileManager.default.createSymbolicLink(at: symlinkHub, withDestinationURL: realHub)

                let server = StubModelServer(files: [InworldFixture.path: data])
                let configuration = URLSessionConfiguration.ephemeral
                configuration.protocolClasses = [StubModelProtocol.self]
                let store = InworldAssetStore(
                    cacheDirectory: symlinkHub,
                    markerDirectory: root.appending(path: "verified"),
                    session: URLSession(configuration: configuration),
                    host: URL(string: "https://\(server.host)")!
                )

                let blobsDir = store.cache.blobsDirectory(repo: repo, kind: .model)
                let snapshot = store.fileURL(for: checkpoint)
                let blob = store.blobURL(for: checkpoint)
                try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
                try FileManager.default.createDirectory(
                    at: snapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try corrupt.write(to: blob)
                try FileManager.default.createSymbolicLink(at: snapshot, withDestinationURL: blob)

                // 1. While a writer holds the blob lock, cleanup removes neither the blob nor the entry,
                // and the lock is in `<cache>/.locks`, not beside the blob.
                let expectedLock = store.cache.lockPath(for: blob).appendingPathExtension("lock")
                #expect(expectedLock.path.contains("/.locks/"))
                let lockFD = try #require(InworldAssetStore.tryAcquireCacheLock(for: blob, in: store.cache))
                await #expect {
                    try await store.verifyAndRecord(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(FileManager.default.fileExists(atPath: snapshot.path))
                #expect(FileManager.default.fileExists(atPath: blob.path))
                #expect(!FileManager.default.fileExists(atPath: blob.appendingPathExtension("lock").path))
                flock(lockFD, LOCK_UN)
                close(lockFD)

                // 2. An entry that `HubCache.storeData` repairs after the mismatch and before the cleanup stays.
                let badEtag = InworldFixture.sha256(corrupt)
                let validEtag = "repaired-\(checkpoint.sha256)"
                try await store.cache.storeData(
                    corrupt,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: badEtag
                )
                let cache = store.cache
                let validBytes = data
                await #expect {
                    try await store.verifyAndRecord(
                        checkpoint,
                        beforeDiscard: {
                            let semaphore = DispatchSemaphore(value: 0)
                            Task.detached {
                                try? await cache.storeData(
                                    validBytes,
                                    repo: repo,
                                    kind: .model,
                                    revision: checkpoint.revision,
                                    filename: checkpoint.path,
                                    etag: validEtag
                                )
                                semaphore.signal()
                            }
                            semaphore.wait()
                        }
                    )
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(snapshot.resolvingSymlinksInPath().lastPathComponent == validEtag)
                #expect(try Data(contentsOf: snapshot) == data)
                #expect(!FileManager.default.fileExists(atPath: blob.appendingPathExtension("lock").path))

                // 3. Two faults at once: the entry links to a corrupt blob of another name,
                // and `blobs/<sha256>` still holds the corrupt bytes of part 1.
                // One installation removes the entry, checks the checkpoint's own blob and removes it,
                // and downloads the file.
                var corrupt2 = data
                corrupt2[1] ^= 0xAA
                try await store.cache.storeData(
                    corrupt2,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: InworldFixture.sha256(corrupt2)
                )
                #expect(try Data(contentsOf: blob) == corrupt)
                let freshStore = InworldAssetStore(
                    cacheDirectory: symlinkHub,
                    markerDirectory: root.appending(path: "verified"),
                    session: URLSession(configuration: configuration),
                    host: URL(string: "https://\(server.host)")!
                )
                try await freshStore.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(freshStore.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
                #expect(try Data(contentsOf: blob) == data)
            }
        }

        /// A cache that cannot make symbolic links copies the blob into the snapshot, and it keeps a blob that exists.
        /// The entries here are regular files, as such a cache makes them.
        /// When the copy fails verification, the store checks the blob itself:
        /// it removes a corrupt blob, so that the installation downloads the file,
        /// and it keeps a valid blob, so that the installation uses it without a download.
        @Test(arguments: [true, false])
        func rejectedCopyRemovesTheBlobOnlyWhenTheBlobIsCorrupt(blobIsCorrupt: Bool) async throws {
            try await withTemporaryDirectory { root in
                let truncated = data.prefix(1_000)
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try FileManager.default.createDirectory(
                    at: snapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                // A corrupt blob has a copy of itself. A valid blob has a copy that was damaged later.
                try (blobIsCorrupt ? truncated : data).write(to: blob)
                try (blobIsCorrupt ? truncated : corrupt).write(to: snapshot)
                let before = try #require(InworldAssetStore.fileIdentity(blob))

                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
                #expect(try Data(contentsOf: blob) == data)
                if blobIsCorrupt {
                    #expect(server.downloadCount(of: checkpoint.path) == 1)
                    #expect(InworldAssetStore.fileIdentity(blob) != before)
                } else {
                    #expect(server.requests.count { $0.method == "GET" } == 0)
                    #expect(InworldAssetStore.fileIdentity(blob) == before)
                }
            }
        }

        /// A corrupt blob without a snapshot entry is removed before the download step,
        /// so one installation repairs the cache.
        /// The cache would otherwise link or copy the blob, which exists, instead of downloading the file.
        @Test func corruptBlobWithoutAnEntryIsReplacedInOneInstallation() async throws {
            try await withTemporaryDirectory { root in
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try data.prefix(1_000).write(to: blob)

                try await store.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: blob) == data)
                #expect(try Data(contentsOf: store.fileURL(for: checkpoint)) == data)
            }
        }

        /// A writer that does not take the cache's lock can replace a corrupt blob
        /// after the store has read it and before the store removes it.
        /// The new blob is another file, so it stays, and the installation uses it without a download.
        @Test(arguments: [true, false])
        func blobReplacedAfterItsCheckIsKept(hasCopiedEntry: Bool) async throws {
            try await withTemporaryDirectory { root in
                let data = data
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                for file in hasCopiedEntry ? [blob, snapshot] : [blob] {
                    try FileManager.default.createDirectory(
                        at: file.deletingLastPathComponent(),
                        withIntermediateDirectories: true
                    )
                    try data.prefix(1_000).write(to: file)
                }

                let replacement = Mutex<InworldAssetStore.FileIdentity?>(nil)
                try await store.install(
                    checkpoint,
                    beforeBlobRemoval: {
                        try? data.write(to: blob, options: .atomic)
                        replacement.withLock { $0 = InworldAssetStore.fileIdentity(blob) }
                    }
                )
                let identity = try #require(replacement.withLock { $0 })
                #expect(InworldAssetStore.fileIdentity(blob) == identity)
                #expect(server.downloadCount(of: checkpoint.path) == 0)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
            }
        }

        /// A new store, as in a new `silence prepare` process, repairs the cache in one installation:
        /// from an entry that links to a corrupt blob, and from a corrupt regular file at the entry's location.
        @Test func freshStoreRecoversFromRejectedSnapshotInSingleInstall() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let repo = Repo.ID(namespace: "example", name: "voice-isolator-test")
                let server = StubModelServer(files: [InworldFixture.path: data])

                // 1. The entry links to a corrupt blob. One installation removes the entry and downloads the file.
                let firstStore = server.makeStore(root: root)
                try await firstStore.cache.storeData(
                    corrupt,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: InworldFixture.sha256(corrupt)
                )
                let snapshot = firstStore.fileURL(for: checkpoint)
                try await firstStore.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(firstStore.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)

                // 2. A corrupt regular file replaces the entry. One installation removes it,
                // and the cache links the valid blob again without a download.
                try FileManager.default.removeItem(at: snapshot)
                try corrupt.write(to: snapshot)
                let secondStore = server.makeStore(root: root)
                #expect(secondStore.status(of: checkpoint) == .missing)
                try await secondStore.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(secondStore.status(of: checkpoint) == .installed)
                #expect(snapshot.resolvingSymlinksInPath().lastPathComponent == checkpoint.sha256)
                #expect(try Data(contentsOf: snapshot) == data)
            }
        }

        /// A valid blob without a snapshot entry is linked and verified without a download.
        /// An error while the store reads the blob propagates, and the blob stays.
        @Test func existingBlobIsLinkedAndVerifiedWithoutADownload() async throws {
            try await withTemporaryDirectory { root in
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try data.write(to: blob)
                let before = try #require(InworldAssetStore.fileIdentity(blob))

                // 1. The blob cannot be read: the error is not a verification failure, and nothing is removed.
                #expect(chmod(blob.path, 0) == 0)
                defer { _ = chmod(blob.path, 0o600) }
                await #expect {
                    _ = try await store.install(checkpoint)
                } throws: { error in
                    (error as? POSIXError)?.code == .EACCES
                }
                #expect(chmod(blob.path, 0o600) == 0)
                let after = try #require(InworldAssetStore.fileIdentity(blob))
                #expect(after.number == before.number)
                #expect(after.size == before.size)
                #expect(store.status(of: checkpoint) == .missing)

                // 2. The blob can be read: the installation verifies it in place.
                try await store.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 0)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(snapshot.resolvingSymlinksInPath().lastPathComponent == checkpoint.sha256)
                #expect(InworldAssetStore.fileIdentity(blob)?.number == before.number)
            }
        }

        /// Another writer holds the blob lock when the installation starts, and the blob is absent.
        /// The writer leaves a truncated blob and releases the lock.
        /// The installation waits for the lock, rejects the blob, removes it and its entry, and throws.
        /// The next installation downloads the file.
        @Test func truncatedBlobThatAWriterLeavesIsRejectedAndRemoved() async throws {
            try await withTemporaryDirectory { root in
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )

                let lockFD = try #require(InworldAssetStore.tryAcquireCacheLock(for: blob, in: store.cache))
                var isLocked = true
                defer {
                    if isLocked {
                        flock(lockFD, LOCK_UN)
                        close(lockFD)
                    }
                }
                #expect(!FileManager.default.fileExists(atPath: blob.path))
                let installation = Task { try await store.install(checkpoint) }
                // The request for the file's metadata comes before the wait for the lock.
                try await waitUntil("the installation asks for the file") {
                    server.requests.contains { $0.method == "HEAD" }
                }
                #expect(!Self.hasEntry(at: snapshot))
                try data.prefix(1_000).write(to: blob)
                flock(lockFD, LOCK_UN)
                close(lockFD)
                isLocked = false

                await #expect {
                    _ = try await installation.value
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains("expected \(data.count) bytes, received 1000 bytes")
                }
                #expect(server.downloadCount(of: checkpoint.path) == 0)
                #expect(store.status(of: checkpoint) == .missing)
                #expect(!FileManager.default.fileExists(atPath: blob.path))
                #expect(!Self.hasEntry(at: snapshot))

                try await store.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
            }
        }

        /// A verified file is available and usable while an installation of the same checkpoint runs,
        /// and another installation then returns at once.
        ///
        /// The test holds the first installation open with the blob's lock,
        /// and in the meantime another writer adds the file and the store verifies it.
        /// The time limit ends the test if the second installation waits for the first.
        @Test(.timeLimit(.minutes(2))) func verifiedFileIsUsableDuringAnInstallation() async throws {
            try await withTemporaryDirectory { root in
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let model = InworldSoundIsolationModel(checkpoint: checkpoint, store: store)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)

                let lockFD = try #require(InworldAssetStore.tryAcquireCacheLock(for: blob, in: store.cache))
                var isLocked = true
                defer {
                    if isLocked {
                        flock(lockFD, LOCK_UN)
                        close(lockFD)
                    }
                }
                let installation = Task { try await store.install(checkpoint) }
                defer { installation.cancel() }
                try await waitUntil("the installation asks for the file", limit: .seconds(90)) {
                    server.requests.contains { $0.method == "HEAD" }
                }
                #expect(model.availability == .unavailable(.assetsInstalling))

                for file in [blob, snapshot] {
                    try FileManager.default.createDirectory(
                        at: file.deletingLastPathComponent(),
                        withIntermediateDirectories: true
                    )
                }
                try data.write(to: blob)
                try FileManager.default.createSymbolicLink(at: snapshot, withDestinationURL: blob)
                try await store.verifyAndRecord(checkpoint)
                #expect(store.isInstalling(checkpoint))
                #expect(model.availability == .available)
                // The bytes are not a checkpoint, so the error shows that the model read the file.
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                await #expect {
                    _ = try await model.makeExecutor(for: request)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .unsupportedCheckpoint
                }
                try await store.install(checkpoint)
                #expect(store.isInstalling(checkpoint))
                #expect(store.progress(for: checkpoint).completedUnitCount == checkpoint.size)

                flock(lockFD, LOCK_UN)
                close(lockFD)
                isLocked = false
                try await installation.value
                #expect(model.availability == .available)
                #expect(server.downloadCount(of: checkpoint.path) == 0)
            }
        }

        /// While another writer holds the blob lock, an installation that finds a corrupt file
        /// throws and changes nothing, and it sends no request. After the writer releases the lock,
        /// one installation repairs the cache.
        /// A directory in the blob's place is reported, and it is not recorded as verified.
        ///
        /// The time limit ends the test if the store removes the entry while the lock is held,
        /// because the download would then wait for that lock.
        @Test(.timeLimit(.minutes(1))) func installationLeavesACorruptFileToTheWriterThatHoldsTheLock() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try FileManager.default.createDirectory(
                    at: snapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try corrupt.write(to: blob)
                try FileManager.default.createSymbolicLink(at: snapshot, withDestinationURL: blob)
                let corruptIdentity = try #require(InworldAssetStore.fileIdentity(blob))

                // 1. The lock is held.
                let lockFD = try #require(InworldAssetStore.tryAcquireCacheLock(for: blob, in: store.cache))
                await #expect {
                    _ = try await store.install(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(server.requests.isEmpty)
                #expect(InworldAssetStore.fileIdentity(blob) == corruptIdentity)
                #expect(InworldAssetStore.fileIdentity(snapshot) == corruptIdentity)
                flock(lockFD, LOCK_UN)
                close(lockFD)

                // 2. The lock is free.
                try await store.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)

                // 3. A directory is at `blobs/<sha256>`, and no entry exists.
                let other = server.makeStore(root: root.appending(path: "other"))
                let directory = other.blobURL(for: checkpoint)
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                await #expect {
                    _ = try await other.install(checkpoint)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains("not a regular file")
                }
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(other.status(of: checkpoint) == .missing)
                var isDirectory: ObjCBool = false
                #expect(FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory))
                #expect(isDirectory.boolValue)
            }
        }

        /// An installation propagates a lookup error other than an absent file and sends no request,
        /// keeps an entry that another writer repairs before the cleanup, and treats a broken link as absent.
        @Test func installPropagatesNonENOENTLookupErrorAndReusesConcurrentlyRepairedSnapshot() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let repo = Repo.ID(namespace: "example", name: "voice-isolator-test")
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let snapshot = store.fileURL(for: checkpoint)
                let snapshotDir = snapshot.deletingLastPathComponent()

                // 1. A `stat` error other than `ENOENT` (`EACCES`) for a valid file propagates, with no request.
                try FileManager.default.createDirectory(at: snapshotDir, withIntermediateDirectories: true)
                try data.write(to: snapshot)
                let validIdentity = try #require(InworldAssetStore.fileIdentity(snapshot))
                #expect(chmod(snapshotDir.path, 0o000) == 0)
                defer { _ = chmod(snapshotDir.path, 0o700) }
                await #expect {
                    _ = try await store.install(checkpoint)
                } throws: { error in
                    (error as? POSIXError)?.code == .EACCES
                }
                #expect(chmod(snapshotDir.path, 0o700) == 0)
                #expect(server.requests.isEmpty)
                #expect(InworldAssetStore.fileIdentity(snapshot) == validIdentity)

                // 2. Another writer repairs a rejected entry before the cleanup.
                // The installation keeps the repaired entry, verifies it, and downloads nothing.
                try await store.cache.storeData(
                    corrupt,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: InworldFixture.sha256(corrupt)
                )
                let repairedEtag = "repaired-\(checkpoint.sha256)"
                let repairedIdentity = Mutex<InworldAssetStore.FileIdentity?>(nil)
                let cache = store.cache
                let validBytes = data
                _ = try await store.install(
                    checkpoint,
                    beforeDiscard: {
                        let semaphore = DispatchSemaphore(value: 0)
                        Task.detached {
                            try? await cache.storeData(
                                validBytes,
                                repo: repo,
                                kind: .model,
                                revision: checkpoint.revision,
                                filename: checkpoint.path,
                                etag: repairedEtag
                            )
                            semaphore.signal()
                        }
                        semaphore.wait()
                        repairedIdentity.withLock { $0 = InworldAssetStore.fileIdentity(snapshot) }
                    }
                )
                let expectedIdentity = try #require(repairedIdentity.withLock { $0 })
                #expect(snapshot.resolvingSymlinksInPath().lastPathComponent == repairedEtag)
                #expect(InworldAssetStore.fileIdentity(snapshot) == expectedIdentity)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(server.downloadCount(of: checkpoint.path) == 0)

                // 3. A broken symbolic link at the entry's location (`ENOENT`) is absent, and it is replaced.
                let freshStore = server.makeStore(root: root, markers: "broken-link-markers")
                try FileManager.default.removeItem(at: snapshot)
                try FileManager.default.createSymbolicLink(
                    at: snapshot,
                    withDestinationURL: root.appending(path: "missing-target")
                )
                _ = try await freshStore.install(checkpoint)
                #expect(freshStore.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
            }
        }

        /// Asset verification bounds reads to the pinned length, catches growing files with the EOF probe,
        /// and rejects a writerless FIFO without blocking (isolated in a child process with a timeout).
        @Test func verificationBoundsGrowingFileReadAndRejectsFIFOInChildProcess() async throws {
            try await withTemporaryDirectory { root in
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: snapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try data.write(to: snapshot)

                // 1. Appending after the first descriptor check triggers the bounded-read EOF probe.
                await #expect {
                    try await store.verifyAndRecord(
                        checkpoint,
                        afterFirstCheck: {
                            if let handle = try? FileHandle(forUpdating: snapshot) {
                                _ = try? handle.seekToEnd()
                                try? handle.write(contentsOf: Data(repeating: 4, count: 32))
                                try? handle.close()
                            }
                        }
                    )
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains("grew while it was read")
                }

                // 2. Run the writerless FIFO check in an isolated child process with a hard timeout so a missing
                // `O_NONBLOCK` kills only the child instead of stalling the test suite.
                #if os(macOS)
                    let executable = ProcessInfo.processInfo.arguments[0]
                    if executable.hasSuffix("swiftpm-testing-helper"),
                        let bundleIndex = ProcessInfo.processInfo.arguments.firstIndex(of: "--test-bundle-path"),
                        bundleIndex + 1 < ProcessInfo.processInfo.arguments.count
                    {
                        let bundlePath = ProcessInfo.processInfo.arguments[bundleIndex + 1]
                        let fifo = root.appending(path: "pipe.fifo")
                        let ranMarker = root.appending(path: "child-ran")
                        #expect(mkfifo(fifo.path, 0o600) == 0)

                        let process = Process()
                        process.executableURL = URL(fileURLWithPath: executable)
                        process.arguments = [
                            "--test-bundle-path", bundlePath,
                            "--filter", "InworldAssetTests/fifoChildVerificationHelper",
                            "--testing-library", "swift-testing",
                        ]
                        var environment = ProcessInfo.processInfo.environment
                        environment["ANYSOUNDISOLATOR_VERIFY_FIFO_PATH"] = fifo.path
                        environment["ANYSOUNDISOLATOR_FIFO_CHILD_RAN"] = ranMarker.path
                        environment["ENABLE_MLX_TESTS"] = "1"
                        process.environment = environment
                        let pipe = Pipe()
                        process.standardOutput = pipe
                        process.standardError = pipe
                        let (exit, finish) = AsyncStream<Void>.makeStream()
                        process.terminationHandler = { _ in finish.finish() }
                        try process.run()
                        defer { if process.isRunning { kill(process.processIdentifier, SIGKILL) } }

                        let timedOut = Mutex(false)
                        let watchdog = Task {
                            // The child has a process to start and a test bundle to load, also on a busy machine.
                            try? await Task.sleep(for: .seconds(60))
                            if process.isRunning {
                                timedOut.withLock { $0 = true }
                                kill(process.processIdentifier, SIGKILL)
                            }
                        }
                        for await _ in exit {}
                        watchdog.cancel()

                        #expect(!timedOut.withLock { $0 })
                        #expect(process.terminationReason == .exit)
                        #expect(process.terminationStatus == 0)
                        #expect(FileManager.default.fileExists(atPath: ranMarker.path))
                    }
                #endif
            }
        }

        /// Child-process target invoked by `verificationBoundsGrowingFileReadAndRejectsFIFOInChildProcess`.
        @Test func fifoChildVerificationHelper() async throws {
            guard let fifoPath = ProcessInfo.processInfo.environment["ANYSOUNDISOLATOR_VERIFY_FIFO_PATH"] else {
                return
            }
            try await withTemporaryDirectory { root in
                let fifo = URL(fileURLWithPath: fifoPath)
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [:])
                let store = server.makeStore(root: root)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: snapshot.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try FileManager.default.createSymbolicLink(at: snapshot, withDestinationURL: fifo)

                // Both `InworldAssetStore.verifyAndRecord` and `InworldRuntime.readVerifiedData` must fail promptly.
                await #expect {
                    try await store.verifyAndRecord(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }

                let regular = root.appending(path: "regular.safetensors")
                try Data(repeating: 5, count: 64).write(to: regular)
                let regularIdentity = try #require(InworldAssetStore.fileIdentity(regular))
                #expect {
                    _ = try InworldRuntime.readVerifiedData(from: fifo, matching: regularIdentity)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }

                if let markerPath = ProcessInfo.processInfo.environment["ANYSOUNDISOLATOR_FIFO_CHILD_RAN"] {
                    FileManager.default.createFile(atPath: markerPath, contents: nil)
                }
            }
        }

        @Test func fileThatAnotherToolCachedIsVerifiedWithoutADownload() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let checkpoint = InworldFixture.checkpoint(for: data)
                // One store downloads, as another tool would. A store with other markers sees an unverified file.
                try await server.makeStore(root: root).install(checkpoint)
                // The second store has the stub protocol also, so that the server records any request.
                let other = StubModelServer(files: [:])
                let store = other.makeStore(root: root, markers: "other-markers")
                #expect(store.status(of: checkpoint) == .missing)
                try await store.install(checkpoint)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(other.requests.isEmpty)
            }
        }

        /// The digest runs on the store's file queue, not on the caller's actor.
        /// A verification that is cancelled while it waits for the queue
        /// stops before it reads a block, and it neither records nor removes the file.
        @MainActor @Test func cancelledVerificationStopsBeforeTheNextBlock() async throws {
            let root = try TestAudio.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            // Three blocks of the digest.
            let data = InworldFixture.bytes(3 << 20)
            let server = StubModelServer(files: [InworldFixture.path: data])
            let checkpoint = InworldFixture.checkpoint(for: data)
            try await server.makeStore(root: root).install(checkpoint)
            // A store with other markers sees the file as unverified.
            let store = server.makeStore(root: root, markers: "other-markers")
            #expect(store.status(of: checkpoint) == .missing)

            store.files.queue.suspend()
            var isSuspended = true
            defer { if isSuspended { store.files.queue.resume() } }
            let marks = CallMarks()
            let verification = Task { @MainActor in
                marks.hasStarted = true
                defer { marks.hasReturned = true }
                try await store.verifyAndRecord(checkpoint)
            }
            try await waitUntil("the verification starts") { marks.hasStarted }
            #expect(!marks.hasReturned)
            verification.cancel()
            store.files.queue.resume()
            isSuspended = false
            await #expect(throws: CancellationError.self) { try await verification.value }
            #expect(store.status(of: checkpoint) == .missing)
            #expect(FileManager.default.fileExists(atPath: store.fileURL(for: checkpoint).path))

            try await store.verifyAndRecord(checkpoint)
            #expect(store.status(of: checkpoint) == .installed)
        }

        @Test func replacedFileReadsAsNotInstalled() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let checkpoint = InworldFixture.checkpoint(for: data)
                try await store.install(checkpoint)
                let file = store.fileURL(for: checkpoint).resolvingSymlinksInPath()
                var other = data
                other[0] ^= 0xFF
                try FileManager.default.removeItem(at: file)
                try other.write(to: file)
                #expect(store.status(of: checkpoint) == .missing)
            }
        }

        /// An edit in place keeps the file's number and its size.
        /// The marker also records the file's times, so the edit is noticed without a digest.
        @Test(arguments: [false, true])
        func fileEditedInPlaceReadsAsNotInstalled(restoresModificationDate: Bool) async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)
                let checkpoint = InworldFixture.checkpoint(for: data)
                try await store.install(checkpoint)
                let file = store.fileURL(for: checkpoint).resolvingSymlinksInPath()
                let before = try #require(InworldAssetStore.fileIdentity(file))
                let modified = try #require(
                    try FileManager.default.attributesOfItem(atPath: file.path)[.modificationDate] as? Date
                )

                let handle = try FileHandle(forUpdating: file)
                try handle.seek(toOffset: 100)
                try handle.write(contentsOf: Data([data[100] ^ 0xFF]))
                try handle.close()
                if restoresModificationDate {
                    try FileManager.default.setAttributes([.modificationDate: modified], ofItemAtPath: file.path)
                }

                let after = try #require(InworldAssetStore.fileIdentity(file))
                #expect(after.number == before.number)
                #expect(after.size == before.size)
                #expect(after.changed != before.changed)
                #expect(store.status(of: checkpoint) == .missing)

                // Verification refuses the edited file without a network request, and `install` repairs it.
                let requests = server.requests.count
                await #expect {
                    try await store.verifyAndRecord(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(server.requests.count == requests)
                #expect(store.status(of: checkpoint) == .missing)

                try await store.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 2)
                #expect(store.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: store.fileURL(for: checkpoint)) == data)
            }
        }

        @Test func concurrentRequestsShareOneDownload() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let checkpoint = InworldFixture.checkpoint(for: data)
                let model = InworldSoundIsolationModel(checkpoint: checkpoint, store: server.makeStore(root: root))
                let first = try #require(try await model.assetInstallationRequest())
                let second = try #require(try await model.assetInstallationRequest())
                async let one: Void = first.downloadAndInstall()
                async let two: Void = second.downloadAndInstall()
                _ = try await (one, two)
                #expect(server.downloadCount(of: InworldFixture.path) == 1)
                #expect(first.progress.completedUnitCount == Int64(data.count))
                #expect(second.progress.completedUnitCount == Int64(data.count))
            }
        }

        @Test func isolationNeverDownloads() async throws {
            try await withTemporaryDirectory { root in
                let server = StubModelServer(files: [InworldFixture.path: data])
                let checkpoint = InworldFixture.checkpoint(for: data)
                let model = InworldSoundIsolationModel(checkpoint: checkpoint, store: server.makeStore(root: root))
                let isolator = SoundIsolator(model: model)
                let buffer = try TestAudio.buffer([TestAudio.voice(seconds: 0.5)])
                await #expect {
                    _ = try await isolator.isolate(buffer)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetsUnavailable
                }
                #expect(server.requests.isEmpty)
            }
        }

        @Test func suppliedFileThatIsAbsentIsMissing() async throws {
            let url = URL(fileURLWithPath: "/nonexistent/denoiser.safetensors")
            let model = InworldSoundIsolationModel(assets: .file(url))
            #expect(model.availability == .unavailable(.assetsNotInstalled))
            await #expect {
                _ = try await model.assetInstallationRequest()
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .assetsUnavailable
            }
            let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
            await #expect {
                _ = try await model.makeExecutor(for: request)
            } throws: { error in
                (error as? SoundIsolationError)?.kind == .assetsUnavailable
            }
        }

        /// MLX loads from a file URL only and stops the program for another URL,
        /// so a location that is not a file URL must not read as available, even when its path names a file.
        @Test func suppliedLocationThatIsNotAFileURLIsMissing() async throws {
            try await withTemporaryDirectory { root in
                let file = root.appending(path: "denoiser.safetensors")
                try Data([0]).write(to: file)
                let url = try #require(URL(string: "https://example.com\(file.path(percentEncoded: true))"))
                #expect(FileManager.default.fileExists(atPath: url.path))
                let model = InworldSoundIsolationModel(assets: .file(url))
                #expect(model.availability == .unavailable(.assetsNotInstalled))
                let request = SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                await #expect {
                    _ = try await model.makeExecutor(for: request)
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetsUnavailable else {
                        return false
                    }
                    return error.message.contains("not a file URL")
                }
            }
        }

        /// A direct request for a sound that the model does not isolate is refused before any file is read.
        @Test func executorForAnotherSoundIsRefused() async throws {
            let request = SoundIsolationRequest(
                sound: SoundIsolator.Sound(rawValue: "music"),
                sampleRate: 48_000,
                channelCount: 1
            )
            let file = URL(fileURLWithPath: "/nonexistent/denoiser.safetensors")
            let model = InworldSoundIsolationModel(assets: .file(file))
            await #expect {
                _ = try await model.makeExecutor(for: request)
            } throws: { error in
                guard let error = error as? SoundIsolationError, error.kind == .unsupportedSound else { return false }
                return error.message.contains("music")
            }
        }

        /// Invalid requests are rejected before checking availability or loading weights.
        @Test(arguments: [
            (
                SoundIsolationRequest(sound: .voice, sampleRate: .nan, channelCount: 0),
                SoundIsolationError.Kind.invalidAudio
            ),
            (SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 0), .invalidAudio),
            (SoundIsolationRequest(sound: .voice, sampleRate: -1, channelCount: 1), .invalidAudio),
            (SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 65_536), .unsupportedAudioFormat),
            (SoundIsolationRequest(sound: .voice, sampleRate: 16_777_217, channelCount: 1), .unsupportedAudioFormat),
        ])
        func inworldModelRefusesInvalidRequestsBeforeAvailability(
            request: SoundIsolationRequest,
            expectedKind: SoundIsolationError.Kind
        ) async throws {
            let file = URL(fileURLWithPath: "/nonexistent/denoiser.safetensors")
            let model = InworldSoundIsolationModel(assets: .file(file))
            await #expect {
                _ = try await model.makeExecutor(for: request)
            } throws: { error in
                (error as? SoundIsolationError)?.kind == expectedKind
            }
        }

        @Test func builtInCheckpointIsTheReleasedOfflineFile() {
            let model = InworldSoundIsolationModel()
            #expect(model.assets == .builtIn)
            #expect(model.assetByteCount == 256_260_128)
            #expect(model.checkpoint.repository == "inworld/voice-isolator")
            #expect(model.checkpoint.path == "denoiser.safetensors")
            #expect(model.checkpoint.revision.count == 40)
            #expect(model.checkpoint.sha256 == "647335a6aeb4dc706b895532c209d51e0e84a4849d17b339f00d4392a050ae53")
            #expect(model.capabilities.sounds == [.voice])
            #expect(model.capabilities.nativeSampleRates == .fixed(48_000))
            #expect(model.capabilities.nativeChannels == .exact(1))
            #expect(model.capabilities.resamplesOtherSampleRates)
            #expect(model.capabilities.supportsChannelPolicy)

            let customFile = InworldSoundIsolationModel(assets: .file(URL(fileURLWithPath: "/tmp/custom.safetensors")))
            #expect(customFile.capabilities.nativeSampleRates.requiresRuntimeProbe)
            #expect(customFile.capabilities.resamplesOtherSampleRates)
        }

        @Test func version1_5IsTheReleasedFileAndVersion1StaysTheDefault() {
            let model = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
            #expect(model.policy == .both)
            #expect(model.assetByteCount == 523_727_752)
            #expect(model.checkpoint.repository == "inworld/voice-isolator-v1.5")
            #expect(model.checkpoint.path == "denoiser.safetensors")
            #expect(model.checkpoint.revision == "050a26bd6e837e264cdb59c79eeb1c588beea74b")
            #expect(model.checkpoint.sha256 == "1cd585365e4a1666c8ea6b016eaabf083bba4bf580ba97ef1f44965e0c890744")
            #expect(model.capabilities.nativeSampleRates == .fixed(48_000))
            #expect(InworldSoundIsolationModel(assets: .builtInV1_5).policy == nil)

            #expect(InworldSoundIsolationModel().checkpoint == .offline)
            #expect(InworldSoundIsolationModel().policy == nil)
            // Here the internal initializer is visible too, and the call still means the public one.
            #expect(InworldSoundIsolationModel(policy: .foreground).assets == .builtIn)
        }

        @Test func attributionNamesTheVersion() {
            let version1 = InworldSoundIsolationModel().attribution
            #expect(version1.contains("(voice-isolator-v1)"))
            #expect(version1.hasSuffix("https://huggingface.co/inworld/voice-isolator"))
            let version1_5 = InworldSoundIsolationModel(assets: .builtInV1_5).attribution
            #expect(version1_5.contains("(voice-isolator-v1.5)"))
            #expect(version1_5.hasSuffix("https://huggingface.co/inworld/voice-isolator-v1.5"))
            // The version of a file that the app supplies is not known.
            let file = InworldSoundIsolationModel(assets: .file(URL(fileURLWithPath: "/tmp/a.safetensors"))).attribution
            #expect(file.contains("Copyright 2026 Inworld AI") && !file.contains("-v1"))
        }

        /// A policy that the built-in checkpoint does not have is an error before a download.
        @Test func policyWithVersion1IsRefusedBeforeTheDownload() async throws {
            try await withTemporaryDirectory { directory in
                let data = InworldFixture.bytes(64)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let model = InworldSoundIsolationModel(
                    policy: .foreground,
                    checkpoint: InworldFixture.checkpoint(for: data),
                    store: server.makeStore(root: directory)
                )
                let isUnsupported: (any Error) -> Bool = {
                    ($0 as? SoundIsolationError)?.kind == .unsupportedConfiguration
                }
                await #expect {
                    _ = try await model.assetInstallationRequest()
                } throws: {
                    isUnsupported($0)
                }
                await #expect {
                    _ = try await model.makeExecutor(
                        for: SoundIsolationRequest(sound: .voice, sampleRate: 48_000, channelCount: 1)
                    )
                } throws: {
                    isUnsupported($0)
                }
                #expect(server.requests.isEmpty)
            }
        }

        // MARK: - Cache location

        @Test func cacheFollowsTheHuggingFaceEnvironment() {
            let support = URL(fileURLWithPath: "/support")
            let home = URL(fileURLWithPath: "/home/user")
            func directory(_ environment: [String: String]) -> String {
                InworldAssetStore.defaultCacheDirectory(
                    environment: environment,
                    applicationSupport: support,
                    home: home
                ).standardizedFileURL.path
            }
            #expect(directory(["HF_HUB_CACHE": "/cache/hub", "HF_HOME": "/hf"]) == "/cache/hub")
            #expect(directory(["HF_HOME": "/hf"]) == "/hf/hub")
            #if os(macOS)
                #expect(directory([:]) == "/home/user/.cache/huggingface/hub")
            #endif
            // A sandboxed app keeps the file in its container's Application Support directory.
            #expect(
                directory(["APP_SANDBOX_CONTAINER_ID": "com.example.app"])
                    == "/support/AnySoundIsolator/HuggingFace/hub"
            )
        }
    }
#endif
