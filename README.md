# AnySoundIsolator

AnySoundIsolator is a Swift package that isolates a sound, such as a voice,
from a recording or a live stream.

```swift
import AnySoundIsolator

let isolator = SoundIsolator()
try await isolator.isolate(contentsOf: recording, to: voice)
```

By default, `SoundIsolator` uses Apple's built-in sound isolation audio unit.
It can isolate live audio without a download.
For recordings, the [`MLX` package trait](#inworld) adds
[Inworld's Voice Isolator](https://github.com/inworld-ai/voice-isolator),
a neural network that runs on the GPU with [MLX](https://github.com/ml-explore/mlx-swift).
It needs a 256 MB or 524 MB download, runs slower, and uses more memory.

Every model preserves the input's sample rate, channel count, and frame count.
Frame `n` of the output corresponds to frame `n` of the input.
The isolator removes the engine's delay so you can crossfade
between the isolated sound and the original.
See [Limitations](#limitations) for timing precision.

## Requirements

- Swift 6.2 or later
- macOS 26 or later, or iOS 26 or later

The Inworld model supports macOS on Apple silicon.
Install the Metal toolchain with `xcodebuild -downloadComponent MetalToolchain`.
Command-line builds need SwiftPM support for MLX's Metal shaders.
MLX Swift 0.31.6 and later need Swift 6.3.
Xcode can also build MLX Swift 0.31.4.
MLX Swift before 0.32.2 removes a compiled function from its cache without taking its evaluation lock.
If your app runs other MLX code on another thread, use 0.32.2 or later.

## Installation

Add the package to your `Package.swift`.

```swift
.package(url: "https://github.com/mattt/AnySoundIsolator", from: "0.2.0")
```

With the default traits, the library has no dependencies.
Enable the `MLX` trait to add the Inworld model,
[MLX Swift](https://github.com/ml-explore/mlx-swift),
and [swift-huggingface](https://github.com/huggingface/swift-huggingface).

```swift
.package(url: "https://github.com/mattt/AnySoundIsolator", from: "0.2.0", traits: ["MLX"])
```

## Usage

### Isolate a recording

Input can be any file `AVAudioFile` reads.
Pass `background` to save the removed sound and `progress` to track progress.

```swift
let isolator = SoundIsolator()
let progress = Progress()
try await isolator.isolate(
    contentsOf: recording,
    to: voice,
    background: background,
    progress: progress
)
```

Use `.wav` or `.caf` to preserve Float32 samples exactly
(`.wav` requires whole-hertz sample rates; `.caf` also preserves fractional rates),
or `.m4a` for a smaller, lossy AAC file.
`SoundIsolator.writableFileExtensions` lists the supported output extensions.
A symbolic link destination must have the same extension, ignoring case, as the file it names.
Both built-in models process recordings in blocks to keep memory use bounded.

The isolator checks the requested sound, both destinations, model capabilities on the source header,
and known encoder format restrictions before staging files,
then writes temporary files alongside the destinations.
Any encoder error discovered while creating or writing a staged file still discards temporary files
and preserves existing destinations.
If isolation fails or you cancel the task before the final check after closing the temporary files,
the isolator discards temporary files and preserves existing destinations.
Once replacement starts after that final check, it runs to completion:
it replaces the background file first, then the isolated sound.
If the second move fails, the new background stays in place.

### Stream results from a file

To play or display results in order, call `streamIsolation(contentsOf:)`.

```swift
let (played, continuation) = AsyncStream<Void>.makeStream()
var queuedCount = 0

for try await audio in isolator.streamIsolation(contentsOf: recording) {
    // Keep at most eight buffers in the player's queue.
    if queuedCount == 8 {
        for await _ in played { break }
    } else {
        queuedCount += 1
    }
    player.scheduleBuffer(audio.buffer) { continuation.yield() }
}
```

Start the player before the loop, because the loop waits for it when the queue is full.
Do not wait for each buffer with `await player.scheduleBuffer(audio.buffer)`:
that call returns after the player has consumed the buffer,
so the next buffer comes too late and leaves a gap of silence.
The compiler can suggest that form for these calls. Ignore the warning here.

Each `IsolatedAudio` contains the isolated `buffer`,
the corresponding `source` frames, and their `framePosition` on the input timeline.

### Isolate live audio

Supply an `AsyncSequence` of `AudioInput` values in a single PCM format.
Unlike `AVAudioPCMBuffer`, `AudioInput` is `Sendable`.
It copies the capture buffer so the audio system can reuse it.

```swift
let (buffers, input) = AsyncStream<AudioInput>.makeStream()
engine.inputNode.installTap(onBus: 0, bufferSize: 4_096, format: nil) { @Sendable buffer, _ in
    input.yield(AudioInput(buffer: buffer))
}
try engine.start()

for try await audio in isolator.streamIsolation(of: buffers) {
    player.scheduleBuffer(audio.buffer, completionHandler: nil)
}
```

The form of `scheduleBuffer` with a completion handler adds the buffer to the player's queue and returns.
The form with `await` would leave gaps, and playback would fall behind the input.

Mark the tap's closure `@Sendable`.
The audio system can call it off the main thread,
and a closure that inherits the main actor stops the app there.

The isolator reads on demand without an input queue.
If capture outpaces isolation, this `AsyncStream` buffers without limit.
Pass `.bufferingNewest(8)` to `makeStream` to drop audio when the buffer is full.
Output frame positions stay consecutive.

Output is deinterleaved Float32.
Engine latency delays the first frames and leaves a tail after input ends.
Buffer sizes can differ, but total frame counts match.
For one buffer in memory, call `isolate(_:)`.

### The background and the mix

`IsolatedAudio` computes the background by subtracting the isolated sound
from the source.
Reading `buffer` or `source` returns an independent copy,
so tasks can share an `IsolatedAudio` value and modify the buffers they obtain without racing.

```swift
let background = audio.background()
let mostlyVoice = try audio.mixed(backgroundLevel: 0.25)
```

The mix, `(1 - level) * buffer + level * source`,
ranges from isolated sound at 0 to source at 1,
and throws a `SoundIsolationError` with kind `.unsupportedConfiguration`
for a nonfinite level or a level outside `0 ... 1`.
For playback with `AVAudioMix`, set the original track's volume to `level`
and the isolated track's volume to `1 - level`.

### Stereo input and a mono engine

When the engine takes one channel and the input has more,
the isolator averages them, processes the downmix once,
and copies the result to each channel.
Only the background retains the differences between channels.
For an interview with one speaker per channel, use `perChannel`.

```swift
let options = IsolationOptions(channelPolicy: .perChannel)
try await isolator.isolate(contentsOf: interview, to: voices, options: options)
```

Processing each channel separately costs more.
In each channel, the isolated sound and background add up to the source.
All isolation methods accept `options`.
A model that accepts all input channels ignores the policy,
as the system model does for stereo.

### Choose a model

Pass a model to `SoundIsolator` and request any assets before isolation.
Read `isolator.capabilities` or `model.capabilities` to inspect supported sounds,
native sample rates and channels, and automatic conversions.
The system model needs no files, so its request is always `nil`.

```swift
let isolator = SoundIsolator(model: SystemSoundIsolationModel(quality: .standard))
guard isolator.isAvailable else { return }
if let request = try await isolator.assetInstallationRequest() {
    try await request.downloadAndInstall()
}
```

`InworldSoundIsolationModel` downloads and verifies one file on request.
Without the file, isolation throws a `SoundIsolationError` with kind `.assetsUnavailable`.

```swift
let isolator = SoundIsolator(model: InworldSoundIsolationModel())
if let request = try await isolator.assetInstallationRequest() {
    print("Downloading \(request.progress.totalUnitCount) bytes")
    try await request.downloadAndInstall()
}
try await isolator.isolate(contentsOf: recording, to: voice)
```

The model runs version 1 of Inworld's checkpoint unless you choose [version 1.5](#versions),
which can keep the main speaker or everyone who talks.

```swift
let model = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
```

### Command-line tool

`silence` isolates the voice in a local file with its default subcommand, `isolate`.
Pass `--background` to save the removed sound.
Use `--channel-policy perChannel` for separate channels
when the model accepts fewer channels than the file has.

```console
$ swift run silence recording.m4a voice.wav
$ swift run silence isolate recording.m4a voice.m4a --background rest.m4a --quality standard
$ swift run silence status
```

With `MLX` enabled, `prepare` verifies the Inworld model in the Hugging Face cache,
downloading it if needed.

```console
$ swift run --traits MLX silence prepare --model inworld
$ swift run --traits MLX silence recording.m4a voice.wav --model inworld
$ swift run --traits MLX silence status --model inworld
```

Use `--model inworld-v1.5` for version 1.5,
and `--voice-policy both` to keep everyone who talks instead of the main speaker.

```console
$ swift run --traits MLX silence prepare --model inworld-v1.5
$ swift run --traits MLX silence interview.m4a voices.wav --model inworld-v1.5 --voice-policy both
```

Use `status` to check availability and installed files.
Neither isolation nor `status` downloads files.
Run `swift run silence --help` for all options.

## Models

### System

`SystemSoundIsolationModel` uses the `kAudioUnitSubType_AUSoundIsolation` audio unit offline.

| | `.high` (default) | `.standard` |
| --- | --- | --- |
| Audio unit sound type | High-quality voice | Voice |
| Delay that the package removes, mono at 48 kHz | 4,440 frames (92.5 ms) | 2,705 frames (56.4 ms) |
| Delay that the package removes, stereo at 48 kHz | 6,360 frames (132.5 ms) | 3,665 frames (76.4 ms) |

The audio unit accepts mono and stereo at the input sample rate.
It processes stereo channels jointly.
The left output depends on the right input,
and identical stereo channels give a different result from mono.
For three or more channels, the [channel policy](#stereo-input-and-a-mono-engine)
selects a mono downmix by default or one audio unit per channel with `perChannel`.

In a live stream, each frame waits for the audio that follows it.
Samples can differ across runs.
On macOS 27 virtual machines, two runs differed in most samples
but kept the same length and timing.
With standard quality, their levels differed by 19 percent.
There, the audio unit also failed to start in some runs, with status -10875 at high quality.

#### Performance

A release build of `silence` processed 10 minutes of synthetic 48 kHz audio
on an M4 Max running macOS 27.0.
Both quality settings took about the same time.

| Input | Time | Peak memory |
| --- | --- | --- |
| Mono | 6.6 to 6.9 s | 41 to 45 MB |
| Stereo | 14.2 to 15.1 s | 41 to 53 MB |

### Inworld

`InworldSoundIsolationModel` is a Swift port of
[Inworld's Voice Isolator](https://github.com/inworld-ai/voice-isolator)
that runs the offline checkpoints for speech with MLX.
The network takes 48 kHz mono audio.
Other rates require resampling.
The default [channel policy](#stereo-input-and-a-mono-engine) gives stereo the same cost as mono.

#### Versions

| | Version 1 (default) | Version 1.5 |
| --- | --- | --- |
| `assets` | `.builtIn` | `.builtInV1_5` |
| Checkpoint | [`voice-isolator-v1`](https://huggingface.co/inworld/voice-isolator) | [`voice-isolator-v1.5`](https://huggingface.co/inworld/voice-isolator-v1.5) |
| `denoiser.safetensors` | 256,260,128 bytes | 523,727,752 bytes |
| Voices | Main speaker | Main speaker (`.foreground`, the default) or everyone who talks (`.both`) |
| Room reverberation | Removes the late part | Keeps it |

The last two rows are Inworld's description of its models.
If you want a dry voice from a recording in an echoing room, use version 1.
Version 1.5 keeps the voice in its room.

Version 1 has no choice of policy.
If you pass a `policy` with `.builtIn`, `assetInstallationRequest()` and isolation
throw a `SoundIsolationError` with kind `.unsupportedConfiguration`, before any download.
For a file that you supply, only the file tells which policies it has.
If it does not have the `policy`, isolation throws the same kind of error after it reads the file,
and `assetInstallationRequest()` does not.

Version 1.5 can also separate sung vocals from music, in stereo.
The package does not have that policy.
About half of the file is for it; the package reads the whole file and keeps only the weights for speech.

In the parity tests, the largest error against Inworld's four reference renders of the two versions
was 6e-7. Inworld's own test accepts 1e-4.

#### Install the model

The model uses one file, `denoiser.safetensors`, from the repository of its version.
`assetInstallationRequest()` returns a request, or `nil` if the model is ready.
It throws if the hardware cannot run the model or a file you supply is missing.
Call `downloadAndInstall()` to fetch the pinned revision,
verify its size and SHA-256 digest, and record verification.
It verifies a valid existing cached file without downloading it again.

If the cached file has a confirmed size or digest mismatch,
installation removes it, and the checkpoint's blob if that also fails the check,
and then downloads and verifies the file in the same call.
A corrupt blob without an entry for the file is also removed first.
A valid blob stays, and installation uses it without a download.
If another process has replaced the file in the meantime, installation verifies and uses that file.

Some failures need a second call:

- Another process leaves a corrupt blob while installation waits for it.
  The cache reuses the blob without a download.
  Installation rejects it, removes it, and throws; the next call downloads the file.
- A downloaded file fails verification. Installation removes it and throws.
- The cached file fails verification while another process holds the cache's lock for it.
  Installation throws at once and removes nothing. Call it again when that process has finished.
- The file changes while it is verified. Installation throws and removes nothing.

If the file is absent and another process is downloading it,
installation waits for that process, without a time limit, until it finishes or you cancel the task.

The download goes into the shared cache before it is verified.
Until verification ends, other tools that use the cache can see a file that this package has not checked,
and a cancelled download leaves its partial file there for the next download to resume.
The package itself loads only a file that it has verified.

Other tools can share the Hugging Face cache.
Set `HF_HUB_CACHE` to choose the cache directory.
Otherwise, the package uses `hub` under `HF_HOME` if set,
or `~/.cache/huggingface/hub`.
Without either variable, a sandboxed app uses
`Application Support/AnySoundIsolator/HuggingFace/hub` in its container,
which the package excludes from backups.
Besides App Sandbox, only downloading requires an entitlement for outgoing network connections.
Pass `assets: .file(url)` to use your own file without downloading or checking its digest
(supplied files must be regular files no larger than 1 GiB).
The file can be either version.
Isolation throws a `SoundIsolationError` with kind `.unsupportedCheckpoint`
if the file's configuration has a feature that the package does not implement.

#### Streaming

As in Inworld's offline render, the stream uses 8-second windows with a 2-second overlap.
The last window ends with the clip.
Every window is full unless the entire clip is shorter than 8 seconds.

After 8 seconds of input, the stream returns the first 6 seconds
and holds 2 seconds for the crossfade.
It then returns 6 seconds for each 6 seconds of input and the rest when input ends.
Streams shorter than 8 seconds return all frames at the end.
Use the system model for live conversation.

#### Performance and memory

These measurements used release builds with MLX Swift 0.33.0
on an M4 Max with 36 GB of memory running macOS 27.0.1,
after the process's first render on 2026-11-20.

| Audio (48 kHz mono) | Time, file to file | Peak memory footprint |
| --- | --- | --- |
| 11 s | 1.17 to 1.21 s | 4.2 GB |
| 1 min | 5.79 to 5.84 s | 4.3 to 4.6 GB |
| 10 min | 58.6 to 59.6 s | 4.4 GB |

These rows are for version 1.
On 2026-12-29, the same Mac isolated one minute of audio seven times with version 1
and seven times with each policy of version 1.5, while other work kept its processors busy.
Compare the versions with each other, and not with the table above.

| Version | Time, file to file | Peak memory footprint |
| --- | --- | --- |
| 1 | 7.6 to 11.1 s | 3.9 to 4.4 GB |
| 1.5, `.foreground` | 7.0 to 9.2 s | 4.0 to 4.8 GB |
| 1.5, `.both` | 7.4 to 9.7 s | 4.1 to 5.0 GB |

With version 1, file output began after about 0.6 s.
Open streams of one version share 256 MB of weights, whatever their policies, and process one window at a time
to keep memory use bounded.

By default, MLX's limit for its cache of freed GPU buffers is its memory limit,
which depends on the Mac's memory.
With that limit, a one-minute render used 5.5 GB and ran 3 percent faster.
The package uses a limit of 512 MiB instead.

The limit, MLX's `Memory.cacheLimit`, is one setting for the whole process,
and the package changes it at two times:

- When an isolation or a stream loads the weights,
  the package saves the current limit and sets 512 MiB,
  unless the limit is already 512 MiB or lower.
  Isolations and streams that use the loaded weights do not change the limit again.
- When the package releases the weights after the last isolation or stream that uses them ends,
  it frees the cached buffers.
  If the limit is still 512 MiB, it puts the saved limit back;
  otherwise, it leaves the limit as it is.

Between these two times, the limit of 512 MiB also applies to other MLX code in the app.
The app, or another package that uses MLX, can change the same setting at any time.
When two packages each save the limit and put it back,
the limit that remains depends on which one releases last.
For example, if another package sets its own limit while this package's limit is in effect,
and this package releases first,
the other package puts back 512 MiB, and that limit stays.
An app that sets its own limit should set it again after its last isolation or stream ends.
The package cannot tell an app's limit of exactly 512 MiB from its own,
so it replaces that limit with the saved one when it releases the weights.

Metal compiles GPU kernels on first use and caches them per app.
An empty cache added about 2.4 s.
Later launches start at full speed unless another process of the app
holds the cache file open, forcing recompilation.
This applies inside and outside the sandbox.
To compile at launch, isolate a short silent buffer.

```swift
let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1)!
let silence = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4_800)!
silence.frameLength = 4_800
_ = try await isolator.isolate(silence)
```

This took 2.6 s with an empty cache and 0.05 s on later launches.

### Custom models

Implement `SoundIsolationModel` for configuration
and `SoundIsolationExecutor` for each stream.
The model declares its `capabilities` (supported sounds, native format rules, and conversions),
and the executor declares its sample rate, channel count, and latency.
One streaming executor serves both buffered and streaming isolation:
single-buffer isolation feeds one block and calls `finish()`.
The isolator resamples in both directions, applies `IsolationOptions` for mono engines,
removes latency, and pads or trims the end to match the input length.
It handles file I/O, progress, background, and mixing.

An executor can return zero or more frames per call.
Input stays in memory until the executor returns matching output.
Waiting until `finish()` requires memory for the whole recording.

This model halves the volume.

```swift
import AnySoundIsolator

struct HalfVolumeModel: SoundIsolationModel {
    var availability: Availability<Never> { .available }

    func makeExecutor(for request: SoundIsolationRequest) async throws -> any SoundIsolationExecutor {
        try request.validate(for: capabilities)
        return HalfVolumeExecutor(sampleRate: request.sampleRate, channelCount: request.channelCount)
    }
}

struct HalfVolumeExecutor: SoundIsolationExecutor {
    let sampleRate: Double
    let channelCount: Int
    let latency = 0

    func process(_ input: AudioSamples) async throws -> AudioSamples {
        try AudioSamples(channels: input.channels.map { channel in channel.map { $0 * 0.5 } })
    }

    func finish() async throws -> AudioSamples {
        try AudioSamples(channelCount: channelCount)
    }
}

let isolator = SoundIsolator(model: HalfVolumeModel())
```

Report required files in `availability` and return an installation request
from `assetInstallationRequest()`.
If files are missing, `makeExecutor(for:)` throws `SoundIsolationError.assetsUnavailable`.

## Limitations

- The package does not have Inworld's realtime checkpoint,
  or the policy of version 1.5 that separates sung vocals from music.
- Inworld does not run on an Intel Mac and is untested with less than 36 GB of memory.
  The library compiles for iOS with the `MLX` trait, but nobody has run it there.
  On a Mac, the process used more than 4 GB,
  likely more than iOS gives to most apps.
  Do not rely on this model on iOS.
- In mono, the audio unit reports 92.5 ms of delay at high quality
  and about 56.35 ms at standard quality.
  The package rounds to a whole frame.
  Fractional delays can put the output less than one frame off the input timeline,
  as at 44.1 kHz or at 16 kHz with standard quality.
- At standard quality, the measured voice delay was one frame less than the audio unit reported.
- Extract audio from video files before isolation.
- The package hasn't been tested on a physical iPhone,
  and the Inworld model hasn't been tested on macOS 26.
  The package's tests run the Inworld model with MLX Swift 0.33.0 only.

## Migrating from version 0.1

Version 0.2 settles the public API ahead of 1.0.
Update callers from 0.1.0 as follows.

### `SoundIsolationError` is now a struct with `kind` and `context`

`SoundIsolationError` changed from an enum to a struct
with an extensible `kind` (`SoundIsolationError.Kind`)
and `context` (`SoundIsolationError.Context`, carrying `debugDescription` and `underlyingError`).
`missingAssets` is now `.assetsUnavailable`,
and `unsupportedConfiguration` is split into `.unsupportedSound`, `.unsupportedAudioFormat`,
`.unsupportedOutput`, `.unsupportedCheckpoint`, and `.unsupportedConfiguration`.
A new `.invalidState` kind reports well-formed calls after `finish()`
on an executor returned by `InworldSoundIsolationModel`,
and overlapping `next()` calls on copies of one `IsolationStream` iterator.

Several error classifications also changed:

- Excess PCM dimensions (more than 65,535 channels or sample rates above 16,777,216 Hz)
  now report `.unsupportedAudioFormat` instead of `.invalidAudio`.
- Missing Inworld checkpoint weights now report `.unsupportedCheckpoint` instead of `.invalidResult`.
- Direct calls to `InworldSoundIsolationModel.makeExecutor(for:)` now wrap native loader errors
  in `.backendFailure` instead of rethrowing raw MLX errors.

Before:

```swift
do {
    try await isolator.isolate(contentsOf: recording, to: voice)
} catch SoundIsolationError.missingAssets(let message) {
    print(message)
} catch SoundIsolationError.backendFailure(let underlying) {
    print(underlying)
}
```

After:

```swift
do {
    try await isolator.isolate(contentsOf: recording, to: voice)
} catch let error as SoundIsolationError where error.kind == .assetsUnavailable {
    print(error.message)
} catch let error as SoundIsolationError where error.kind == .backendFailure {
    if let underlying = error.underlyingError { print(underlying) }
}
```

### Extensible option, quality, asset, and availability-reason structs

`IsolationOptions.ChannelPolicy`, `SystemSoundIsolationModel.Quality`,
`SystemSoundIsolationModel.UnavailableReason`, `InworldSoundIsolationModel.UnavailableReason`,
and `InworldSoundIsolationModel.Assets` changed from enums to structs
with static properties and factory methods.
Replace exhaustive `switch` statements with equality checks or add a `default` case.
`ChannelPolicy` and `Quality` no longer conform to `CaseIterable` or `RawRepresentable`.

For `InworldSoundIsolationModel.Assets`, adding a `default` case cannot extract the `URL`
from `case .file(let url)`; retain the `URL` you passed in if you need it afterward.
`Assets.file(_:)` now standardizes file URLs immediately when the `Assets` value is created
(previously done in `InworldSoundIsolationModel.init`),
and supplied files no longer need a `.safetensors` filename extension.

### `SoundIsolationModel.capabilities` replaces `supportedSounds`

Custom models now declare `capabilities: SoundIsolationCapabilities` instead of `supportedSounds`,
and `SoundIsolationRequest.validate(for:)` enforces those capabilities before executor creation.
Because `SoundIsolationModel.capabilities` has a default implementation (voice only,
with runtime-determined native sample rates and channels),
a 0.1 custom model that still declares `supportedSounds` compiles without an error
and silently falls back to voice-only capabilities.
Replace `supportedSounds` with `capabilities` in every custom model that supports another sound.

Before:

```swift
struct MusicModel: SoundIsolationModel {
    var availability: Availability<Never> { .available }
    var supportedSounds: Set<SoundIsolator.Sound> { [SoundIsolator.Sound(rawValue: "music")] }
    ...
}
```

After:

```swift
struct MusicModel: SoundIsolationModel {
    var availability: Availability<Never> { .available }
    var capabilities: SoundIsolationCapabilities {
        SoundIsolationCapabilities(
            sounds: [SoundIsolator.Sound(rawValue: "music")],
            nativeSampleRates: .fixed(48_000),
            nativeChannels: .range(1 ... 2)
        )
    }
    ...
}
```

### `AudioSamples` initializers throw and `channels` is read-only externally

`AudioSamples.init(channels:)`, `AudioSamples.init(channelCount:)`,
and `AudioSamples.init(channelCount:frameCount:)` now throw a `SoundIsolationError`
with kind `.invalidAudio`.
Inputs that trapped in version 0.1 (unequal channel lengths and negative counts) now throw instead of trapping.
Version 0.2 also rejects inputs that version 0.1 previously accepted:
zero channels, more than 65,535 channels, frame counts above `Int32.max`,
and total sample counts (`channelCount * frameCount`) above `Int32.max`.
`AudioSamples.channels` can no longer be mutated from outside the package.

Before:

```swift
let samples = AudioSamples(channels: [left, right])
```

After:

```swift
let samples = try AudioSamples(channels: [left, right])
```

### `IsolatedAudio.mixed(backgroundLevel:)` throws and the buffer initializer is internal

`IsolatedAudio.mixed(backgroundLevel:)` now throws `.unsupportedConfiguration`
when `backgroundLevel` is nonfinite or outside `0 ... 1`.
`IsolatedAudio.init(buffer:source:framePosition:)` is now internal.

Before:

```swift
let mix = audio.mixed(backgroundLevel: 0.25)
```

After:

```swift
let mix = try audio.mixed(backgroundLevel: 0.25)
```

### `AudioFileBuffers` and `SoundIsolator.model` are no longer public

`AudioFileBuffers` and `AudioFileBuffers.AsyncIterator` are now internal.
`SoundIsolator.streamIsolation(contentsOf:options:)` returns
`some AsyncSequence<IsolatedAudio, any Error> & Sendable`
instead of `IsolationStream<AudioFileBuffers>`.
`SoundIsolator.model` is now private; read `isolator.capabilities` and `isolator.isAvailable` instead.

### `IsolationOptions` and `SoundIsolationRequest` drop `Hashable`

`IsolationOptions` and `SoundIsolationRequest` conform to `Sendable` and `Equatable`,
not `Hashable`, so 1.x can add `Equatable` per-call custom options without breaking dictionary keys.

### Buffer copies and pointer lifetime

`AudioInput.buffer`, `IsolatedAudio.buffer`, and `IsolatedAudio.source`
now return independent copies on each access instead of sharing mutable storage.
A pointer read from `audio.buffer.floatChannelData![0]` can outlive that temporary copy
even while `audio` remains alive.
Bind the returned buffer to a local variable and keep it alive while reading its pointer:

```swift
let buffer = audio.buffer
withExtendedLifetime(buffer) {
    if let channel = buffer.floatChannelData?[0] {
        // Read up to Int(buffer.frameLength) samples from `channel`.
    }
}
```

### Stricter validation

- Unsupported sounds fail with `.unsupportedSound` before asset preparation,
  file access, buffer conversion, or reading from a stream.
- Model capability limits are enforced on file headers (including empty files)
  and on buffer formats before staging files, converting PCM, or creating executors.
- Nonfinite PCM samples (`NaN`, `infinity`, `-infinity`) fail with `.invalidAudio`
  before reaching any engine.
  During `SoundIsolator` isolation calls (buffers, streams, and files),
  nonfinite engine or resampled outputs and Float32-overflowing background differences
  (`source - isolated`) fail with `.invalidResult`;
  direct calls to an executor's `process(_:)` or `finish()` return the engine's own samples.
- Copies of one `IsolationStream.AsyncIterator` share one cursor and completion state.
  An overlapping `next()` call on a copy throws `.invalidState` without ending
  the active call or the stream.
- Symbolic link destinations whose target has a different path extension (ignoring case)
  fail with `.unsupportedOutput`.
- Known output encoder restrictions (such as fractional sample rates for `.wav`,
  or unsupported sample rates and channel counts for `.m4a`)
  fail with `.unsupportedAudioFormat` before staging files,
  distinct from I/O errors (`.backendFailure`).
- Well-formed calls to `process(_:)` or `finish()` on a direct `InworldSoundIsolationExecutor`
  after `finish()` fail with `.invalidState`
  (`InworldSoundIsolationExecutor` still validates channel count and sample finiteness first,
  and `SystemSoundIsolationExecutor` continues rendering).

## Development

The [mise](https://mise.jdx.dev/) tasks use Swift from the selected Xcode.
MLX tasks require Apple silicon and the Metal toolchain.

| Task | Description |
| --- | --- |
| `mise run setup` | Resolve package dependencies. |
| `mise run build` | Build the library and the `silence` command. |
| `mise run build:ios` | Compile the library for iOS. |
| `mise run build:mlx` | Build the library and `silence` with the `MLX` trait. |
| `mise run build:mlx:ios` | Compile the library for iOS with the `MLX` trait. |
| `mise run test` | Run the tests, which make their own audio. |
| `mise run test:mlx` | Run the tests with the `MLX` trait and its GPU tests, without a download. |
| `mise run test:parity` | Compare the Inworld models with Inworld's golden fixtures. Downloads the checkpoints (256 MB and 524 MB) unless they are in the Hugging Face cache. |
| `mise run fetch:fixtures` | Download Inworld's golden fixtures (8 MB, CC BY 4.0) into `Fixtures/`, which Git ignores. |
| `mise run prepare:inworld` | Download and verify the Inworld version 1 checkpoint (256 MB). |
| `mise run prepare:inworld-v1.5` | Download and verify the Inworld version 1.5 checkpoint (524 MB). |
| `mise run lint` | Check the formatting of the Swift sources. |
| `mise run format` | Format the Swift sources in place. |

## License

AnySoundIsolator is available under the [Apache License, Version 2.0](LICENSE).
Inworld publishes its code and weights under the same license.
See [NOTICE](NOTICE) for attribution.
Apps can display `InworldSoundIsolationModel().attribution`.
