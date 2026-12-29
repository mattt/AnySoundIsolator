# ``AnySoundIsolator``

Isolate a voice or other sound from recorded or live audio.

## Overview

Create a ``SoundIsolator`` with a ``SoundIsolationModel``.
The default ``SystemSoundIsolationModel`` uses Apple's sound isolation audio unit without a download.

```swift
let isolator = SoundIsolator()
try await isolator.isolate(contentsOf: recording, to: voice)
```

Use ``SoundIsolator/isolate(contentsOf:to:background:options:progress:)`` for files,
``SoundIsolator/isolate(_:options:)`` for one buffer,
or ``SoundIsolator/streamIsolation(of:options:)`` for a sequence of buffers.
For results as a file is processed, use ``SoundIsolator/streamIsolation(contentsOf:options:)``.

The isolator compensates for the latency each engine reports
and preserves the input's sample rate, channel count, and frame count.
Each ``IsolatedAudio`` holds the matching input frames
and computes each channel's background (input minus isolated sound) or a mix.

``IsolationOptions/channelPolicy`` applies
when the input has more channels than the engine accepts.
By default, the isolator averages the channels, runs a mono engine once
even for stereo input, and copies the result to every channel.

Install model files with the ``AssetInstallationRequest`` from
``SoundIsolator/assetInstallationRequest()``.
Isolation never downloads files.

### The Inworld model

For recordings, the `MLX` trait adds `InworldSoundIsolationModel`,
which runs Inworld's Voice Isolator on the GPU with MLX.

```swift
let isolator = SoundIsolator(model: InworldSoundIsolationModel())
if let request = try await isolator.assetInstallationRequest() {
    try await request.downloadAndInstall()
}
try await isolator.isolate(contentsOf: recording, to: voice)
```

The request downloads and verifies one file, 256 MB for version 1 of the model, in the Hugging Face cache.
In a sandboxed app, the file goes into the app's container
unless `HF_HUB_CACHE` or `HF_HOME` names another directory.

Version 1.5 is a 524 MB file, and it has a choice of voices:
the main speaker, or everyone who talks.

```swift
let model = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
```

As Inworld describes them, version 1 removes the late part of a room's reverberation,
and version 1.5 keeps it.
Version 1 is the default, and it accepts no policy.

On 2026-11-20, an Apple M4 Max processed about 10 seconds of audio per second.
Peak memory use was 4.2 to 4.6 GB with version 1.
On 2026-12-29, it was 4.0 to 5.0 GB with version 1.5.
The network works in windows of 8 seconds,
so a stream receives its first frames after 8 seconds of input,
or at the end of a shorter input.
File and stream input produce the same frames for the same audio.

The trait supports macOS on Apple silicon.
The model compiles for iOS, but it is not run there,
and its memory use on a Mac is likely more than iOS gives to most apps.
Only documentation built with the trait includes the model's symbols.

## Topics

### Isolation

- ``SoundIsolator``
- ``IsolationOptions``
- ``IsolatedAudio``
- ``IsolationStream``

### Input

- ``AudioInput``

### Models

- ``SystemSoundIsolationModel``

### Custom models

- ``SoundIsolationModel``
- ``SoundIsolationCapabilities``
- ``SoundIsolationExecutor``
- ``SoundIsolationRequest``
- ``AudioSamples``

### Preparation and errors

- ``Availability``
- ``AssetInstallationRequest``
- ``SoundIsolationError``
