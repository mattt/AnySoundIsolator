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

        /// A misdirected snapshot link pointing to another revision's valid blob leaves both the other revision's
        /// blob and the shared snapshot untouched on verification failure, and retrying `install` bypasses the
        /// rejected entry and repairs the snapshot.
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

                // Retrying `install` bypasses the rejected snapshot entry, downloads `secondData`, and recovers.
                server.setFile(InworldFixture.path, secondData)
                try await store.install(secondCheckpoint)
                #expect(store.status(of: secondCheckpoint) == .installed)
                #expect(try Data(contentsOf: secondSnapshot) == secondData)
                #expect(try Data(contentsOf: firstSnapshot) == firstData)
                #expect(FileManager.default.fileExists(atPath: firstBlob.path))
            }
        }

        /// Cleanup leaves shared snapshots untouched so a concurrent `HubCache` write repairing a link is never
        /// deleted, respects blob locks, and keeps lock files inside `.locks` even through a symlinked cache root.
        @Test func cleanupLeavesLockedOrReplacedFilesIntact() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let repo = Repo.ID(namespace: "example", name: "voice-isolator-test")

                // Use a symlinked cache root (`hub-link -> real-hub`) to verify locks stay inside `.locks`.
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

                // 1. Holding the blob lock prevents `discardBlob` from deleting the contested blob,
                // and the lock lives inside `<symlinkHub>/.locks/...` rather than beside the blob.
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

                // 2. A real `HubCache.storeData` write repairing the snapshot to another valid blob right before
                // cleanup is never deleted.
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
                    try await store.verifyAndRecord(checkpoint) {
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
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(FileManager.default.fileExists(atPath: snapshot.path))
                #expect(try Data(contentsOf: snapshot) == data)
                #expect(!FileManager.default.fileExists(atPath: blob.appendingPathExtension("lock").path))

                // 3. A fresh store over the same cache recovers from a newly placed corrupt entry in one `install`.
                var corrupt2 = data
                corrupt2[1] ^= 0xAA
                let badEtag2 = InworldFixture.sha256(corrupt2)
                try await store.cache.storeData(
                    corrupt2,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: badEtag2
                )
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
            }
        }

        /// A fresh store (as in a new `silence prepare` CLI process) recovers in one `install` call from both
        /// a rejected misdirected snapshot symlink and a corrupt regular file at the snapshot path.
        @Test func freshStoreRecoversFromRejectedSnapshotInSingleInstall() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let repo = Repo.ID(namespace: "example", name: "voice-isolator-test")
                let server = StubModelServer(files: [InworldFixture.path: data])

                // 1. First store rejects a misdirected snapshot link pointing to a corrupt blob.
                let firstStore = server.makeStore(root: root)
                try await firstStore.cache.storeData(
                    corrupt,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: InworldFixture.sha256(corrupt)
                )
                await #expect {
                    try await firstStore.verifyAndRecord(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                let snapshot = firstStore.fileURL(for: checkpoint)
                #expect(FileManager.default.fileExists(atPath: snapshot.path))

                // A brand-new store over the same cache repairs the rejected snapshot in a single `install`.
                let secondStore = server.makeStore(root: root)
                try await secondStore.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 1)
                #expect(secondStore.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)

                // 2. Replace the snapshot with a corrupt regular file; a third fresh store recovers in one `install`.
                try FileManager.default.removeItem(at: snapshot)
                try corrupt.write(to: snapshot)
                let thirdStore = server.makeStore(root: root)
                #expect(thirdStore.status(of: checkpoint) == .missing)
                try await thirdStore.install(checkpoint)
                #expect(server.downloadCount(of: checkpoint.path) == 2)
                #expect(thirdStore.status(of: checkpoint) == .installed)
                #expect(try Data(contentsOf: snapshot) == data)
            }
        }

        /// Cancelling or encountering a read error while checking an existing valid shared blob during installation
        /// propagates the error without deleting the blob or publishing the snapshot.
        @Test func cancellationAndReadErrorDuringExistingBlobHashPreserveValidBlob() async throws {
            try await withTemporaryDirectory { root in
                // 3 MiB spans multiple 1 MiB hash blocks so cancellation fires mid-hash.
                let largeData = InworldFixture.bytes(3 << 20)
                let checkpoint = InworldFixture.checkpoint(for: largeData)
                let server = StubModelServer(files: [InworldFixture.path: largeData])
                let store = server.makeStore(root: root)

                let blob = store.blobURL(for: checkpoint)
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(
                    at: blob.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try largeData.write(to: blob)
                let beforeIdentity = try #require(InworldAssetStore.fileIdentity(blob))
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))

                // 1a. Cancel mid-hash (block 1 of 3) while checking the existing shared blob after download.
                let midHashCancelled = Task {
                    try await store.install(
                        checkpoint,
                        onExistingBlobHashBlock: {
                            withUnsafeCurrentTask { $0?.cancel() }
                        }
                    )
                }
                await #expect(throws: CancellationError.self) { _ = try await midHashCancelled.value }
                #expect(InworldAssetStore.fileIdentity(blob) == beforeIdentity)
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))

                // 1b. Cancel on the last hash block (block 3 of 3) so hashing finishes and execution reaches
                // the cancellation check immediately before `cache.storeFile(...)`.
                let blocksHashed = Mutex(0)
                let lastBlockCancelled = Task {
                    try await store.install(
                        checkpoint,
                        onExistingBlobHashBlock: {
                            let count = blocksHashed.withLock { count -> Int in
                                count += 1
                                return count
                            }
                            if count == 3 {
                                withUnsafeCurrentTask { $0?.cancel() }
                            }
                        }
                    )
                }
                await #expect(throws: CancellationError.self) { _ = try await lastBlockCancelled.value }
                #expect(blocksHashed.withLock { $0 } == 3)
                #expect(InworldAssetStore.fileIdentity(blob) == beforeIdentity)
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))

                // 2. An I/O error while reading the existing shared blob also propagates without deleting the blob.
                #expect(chmod(blob.path, 0) == 0)
                defer { _ = chmod(blob.path, 0o600) }
                await #expect(throws: (any Error).self) {
                    _ = try await store.install(checkpoint)
                }
                #expect(chmod(blob.path, 0o600) == 0)
                let afterIdentity = try #require(InworldAssetStore.fileIdentity(blob))
                #expect(afterIdentity.device == beforeIdentity.device)
                #expect(afterIdentity.number == beforeIdentity.number)
                #expect(afterIdentity.size == beforeIdentity.size)
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))
            }
        }

        /// Installation stops before publishing when the existing blob check cannot finish:
        /// when the blob lock stays busy, when removing a confirmed-corrupt blob fails, or when
        /// looking up the blob fails for a non-ENOENT reason.
        @Test func installationStopsBeforePublishingWhenBlobCheckCannotFinish() async throws {
            try await withTemporaryDirectory { root in
                var corrupt = data
                corrupt[0] ^= 0xFF
                let checkpoint = InworldFixture.checkpoint(for: data)
                let server = StubModelServer(files: [InworldFixture.path: data])
                let store = server.makeStore(root: root)

                let blob = store.blobURL(for: checkpoint)
                let blobsDir = blob.deletingLastPathComponent()
                let snapshot = store.fileURL(for: checkpoint)
                try FileManager.default.createDirectory(at: blobsDir, withIntermediateDirectories: true)
                try corrupt.write(to: blob)

                // 1. Busy blob lock: installation retries until timeout and throws without publishing.
                let lockFD = try #require(InworldAssetStore.tryAcquireCacheLock(for: blob, in: store.cache))
                await #expect {
                    _ = try await store.install(checkpoint, blobLockTimeout: .milliseconds(60))
                } throws: { error in
                    guard let error = error as? SoundIsolationError, error.kind == .assetVerificationFailed else {
                        return false
                    }
                    return error.message.contains("cache lock")
                }
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))
                flock(lockFD, LOCK_UN)
                close(lockFD)

                // 2. Removal failure on confirmed-corrupt blob: read-only blobs directory stops publication.
                #expect(chmod(blobsDir.path, 0o500) == 0)
                defer { _ = chmod(blobsDir.path, 0o700) }
                await #expect(throws: (any Error).self) {
                    _ = try await store.install(checkpoint)
                }
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))
                #expect(chmod(blobsDir.path, 0o700) == 0)

                // 3. Non-ENOENT lookup failure on blob (`EACCES` on blobs directory) propagates `POSIXError.EACCES`
                // directly from the blob check before `cache.storeFile` runs.
                #expect(chmod(blobsDir.path, 0o000) == 0)
                await #expect {
                    _ = try await store.install(checkpoint)
                } throws: { error in
                    (error as? POSIXError)?.code == .EACCES
                }
                #expect(chmod(blobsDir.path, 0o700) == 0)
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))

                // 4. Non-regular entry (a directory) at `blobs/<sha256>` fails the blob check before `cache.storeFile`
                // can link the snapshot to it.
                try FileManager.default.removeItem(at: blob)
                try FileManager.default.createDirectory(at: blob, withIntermediateDirectories: true)
                await #expect {
                    _ = try await store.install(checkpoint)
                } throws: { error in
                    (error as? SoundIsolationError)?.kind == .assetVerificationFailed
                }
                #expect(!FileManager.default.fileExists(atPath: snapshot.path))
            }
        }

        /// Installation propagates non-ENOENT snapshot lookup errors without downloading, treats broken
        /// symlinks as missing, and reuses a valid snapshot repaired concurrently before publication.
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

                // 1. A non-ENOENT `stat` error (`EACCES`) on an unmarked valid snapshot propagates with zero downloads.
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

                // 2. If another writer repairs a rejected snapshot before publication, `install` verifies
                // and reuses the repaired snapshot instead of replacing it.
                try await store.cache.storeData(
                    corrupt,
                    repo: repo,
                    kind: .model,
                    revision: checkpoint.revision,
                    filename: checkpoint.path,
                    etag: InworldFixture.sha256(corrupt)
                )
                let repairedEtag = "repaired-\(checkpoint.sha256)"
                let repairedTarget = Mutex<URL?>(nil)
                let repairedIdentity = Mutex<InworldAssetStore.FileIdentity?>(nil)
                let validBytes = data
                _ = try await store.install(
                    checkpoint,
                    beforePublishing: {
                        try? await store.cache.storeData(
                            validBytes,
                            repo: repo,
                            kind: .model,
                            revision: checkpoint.revision,
                            filename: checkpoint.path,
                            etag: repairedEtag
                        )
                        repairedTarget.withLock { $0 = snapshot.resolvingSymlinksInPath() }
                        repairedIdentity.withLock { $0 = InworldAssetStore.fileIdentity(snapshot) }
                    }
                )
                let expectedTarget = try #require(repairedTarget.withLock { $0 })
                let expectedIdentity = try #require(repairedIdentity.withLock { $0 })
                #expect(expectedTarget.lastPathComponent == repairedEtag)
                #expect(snapshot.resolvingSymlinksInPath() == expectedTarget)
                #expect(InworldAssetStore.fileIdentity(snapshot) == expectedIdentity)
                #expect(store.status(of: checkpoint) == .installed)

                // 3. A broken symlink at the snapshot path (`ENOENT` on `stat`) is treated as missing and repaired.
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
                            try? await Task.sleep(for: .seconds(5))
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
