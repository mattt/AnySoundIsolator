// This file is adapted from Inworld Voice Isolator (https://github.com/inworld-ai/voice-isolator),
// Copyright 2026 Inworld AI, licensed under the Apache License, Version 2.0.
// It adapts the configuration in `src/inworld/voice_isolation/model.py`.
// This file was changed from the original:
// the code is rewritten from Python to Swift,
// and it refuses the forms of the network that this package does not port.
// See the NOTICE file.

#if MLX
    import Foundation

    /// The architecture of an Inworld checkpoint, read from the metadata of its safetensors file.
    ///
    /// The package implements the offline, two-sided form of the network.
    /// It refuses a checkpoint that is causal, is dual-mode, or has a look-ahead.
    struct InworldConfiguration: Decodable, Equatable {
        var width: Int
        var blockTypes: [String]
        var numHeads: Int
        var nFFT: Int
        var hopLength: Int
        var sampleRate: Int
        var bandPlan: [[Int]]
        var correctionBound: Float
        var chunkSeconds: Double
        var overlapSeconds: Double
        var exclusiveSelfAttention: Bool
        var exclusiveAxes: String
        var mambaState: Int
        var mambaConv: Int
        var mambaExpand: Int
        var causal: Bool
        var dualMode: Bool
        var lookaheadFrames: Int
        var modeFilm: Bool
        /// The fields that `voice-isolator-v1.5` added, which have no effect in a checkpoint without them.
        var voices = VoiceFields()

        /// The fields for a choice of voices, with the defaults of `model.py`.
        ///
        /// The package uses the first one.
        /// The others describe the branch for sung vocals, which the policies for speech skip.
        struct VoiceFields: Decodable, Equatable {
            /// Whether the checkpoint has one learned row for each policy.
            var policyKnob = false
            var twoStemVocals = false
            var vocalsGatedBranch = false
            var vocalsRefineBlocks = 0
            var stereoCrossChannel = false
            var vocalsChunkSeconds = 0.0

            enum CodingKeys: String, CodingKey {
                case policyKnob = "voice_policy_knob"
                case twoStemVocals = "two_stem_vocals"
                case vocalsGatedBranch = "vocals_gated_branch"
                case vocalsRefineBlocks = "vocals_refine_blocks"
                case stereoCrossChannel = "stereo_cross_channel"
                case vocalsChunkSeconds = "vocals_chunk_seconds"
            }

            init() {}

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                func read<Value: Decodable>(_ value: inout Value, _ key: CodingKeys) throws {
                    value = try container.decodeIfPresent(Value.self, forKey: key) ?? value
                }
                try read(&policyKnob, .policyKnob)
                try read(&twoStemVocals, .twoStemVocals)
                try read(&vocalsGatedBranch, .vocalsGatedBranch)
                try read(&vocalsRefineBlocks, .vocalsRefineBlocks)
                try read(&stereoCrossChannel, .stereoCrossChannel)
                try read(&vocalsChunkSeconds, .vocalsChunkSeconds)
            }
        }

        enum CodingKeys: String, CodingKey {
            case width
            case blockTypes = "block_types"
            case numHeads = "num_heads"
            case nFFT = "n_fft"
            case hopLength = "hop_length"
            case sampleRate = "sample_rate"
            case bandPlan = "band_plan"
            case correctionBound = "correction_bound"
            case chunkSeconds = "chunk_seconds"
            case overlapSeconds = "overlap_seconds"
            case exclusiveSelfAttention = "exclusive_self_attention"
            case exclusiveAxes = "exclusive_axes"
            case mambaState = "mamba_state"
            case mambaConv = "mamba_conv"
            case mambaExpand = "mamba_expand"
            case causal
            case dualMode = "dual_mode"
            case lookaheadFrames = "lookahead_frames"
            case modeFilm = "mode_film"
        }

        /// Fields that affect only training, which `TRAINING_ONLY_FIELDS` in `model.py` lists.
        private static let trainingFields: Set<String> = [
            "activation_checkpointing", "checkpoint_every", "attention_backend", "offline_mode_prob", "dual_distill",
            "hint_sha256", "hint_bf16", "grid_width", "grid_hidden", "grid_kernel", "grid_stride", "grid_heads",
            "grid_qk_channels", "grid_output", "grid_normalize_input", "decision_head",
        ]

        /// Fields that a checkpoint can leave out, and that have only one value that the package implements.
        private static var requiredValues: [String: NSObject] {
            [
                "representation": "bands" as NSString,
                "decoder_type": "complex_mask_residual" as NSString,
                "hint_checkpoint": NSNull(),
                "offline_passes": 1 as NSNumber,
            ]
        }

        /// Reads the configuration from the JSON object in a checkpoint's metadata.
        ///
        /// A field that the package does not know can change what the network computes,
        /// so the initializer refuses it, as `from_dict` in `model.py` does,
        /// unless its value is zero, false, null, or empty, which turns the feature off.
        ///
        /// - Throws: ``SoundIsolationError/unsupportedCheckpoint(_:)`` when the package does not implement a field,
        ///   or a decoding error when the data is not a configuration.
        init(json: Data) throws {
            // For JSON that is not an object, the decoder below throws the error.
            let fields = try JSONSerialization.jsonObject(with: json) as? [String: NSObject] ?? [:]
            let requiredValues = Self.requiredValues
            for (name, value) in requiredValues.sorted(by: { $0.key < $1.key }) {
                if let field = fields[name], field != value {
                    throw Self.refuse("the package does not implement this value of \(name)")
                }
            }
            let unknown = fields.filter { name, field in
                CodingKeys(rawValue: name) == nil && VoiceFields.CodingKeys(rawValue: name) == nil
                    && requiredValues[name] == nil
                    && !Self.trainingFields.contains(name) && !Self.isOff(field)
            }
            if !unknown.isEmpty {
                let names = unknown.keys.sorted().joined(separator: ", ")
                throw Self.refuse("the package does not implement these fields of its configuration: \(names)")
            }
            self = try JSONDecoder().decode(Self.self, from: json)
            voices = try JSONDecoder().decode(VoiceFields.self, from: json)
        }

        /// Whether a value is zero, false, null, or empty.
        private static func isOff(_ value: NSObject) -> Bool {
            switch value {
            case is NSNull: true
            // JSONSerialization reads true and false as numbers.
            case let number as NSNumber: number.doubleValue == 0
            case let string as NSString: string.length == 0
            case let array as NSArray: array.count == 0
            case let object as NSDictionary: object.count == 0
            default: false
            }
        }

        private static func refuse(_ reason: String) -> SoundIsolationError {
            .unsupportedCheckpoint("The Inworld checkpoint is not supported: \(reason).")
        }

        /// Checks that the package implements the architecture.
        ///
        /// - Throws: ``SoundIsolationError/unsupportedCheckpoint(_:)`` with the reason.
        func validate() throws {
            if causal || dualMode || lookaheadFrames != 0 || modeFilm {
                throw Self.refuse("the package runs the offline checkpoint, not a causal or dual-mode one")
            }
            if blockTypes.contains(where: { $0 != "transformer" && $0 != "mamba" }) {
                throw Self.refuse("unknown block type in \(blockTypes)")
            }
            // The limits are far above the released checkpoint.
            // They keep the arithmetic on these values, and the sizes of the arrays, in range.
            if !(1 ... 65_536).contains(width) || !(1 ... 1_024).contains(numHeads) || width % (2 * numHeads) != 0 {
                throw Self.refuse("width \(width) with \(numHeads) heads")
            }
            if !(1 ... 64).contains(mambaExpand) || !(1 ... 1_024).contains(mambaConv) {
                throw Self.refuse("expansion \(mambaExpand) with a convolution of \(mambaConv) taps")
            }
            if blockTypes.count > 1_024 {
                throw Self.refuse("\(blockTypes.count) blocks")
            }
            if mambaState < 1 || mambaState > InworldSelectiveScan.maximumStates {
                throw Self.refuse("state size \(mambaState)")
            }
            if exclusiveSelfAttention && exclusiveAxes != "time" {
                throw Self.refuse("exclusive attention along \(exclusiveAxes)")
            }
            if bandPlan.count > 1_024
                || bandPlan.contains(where: { $0.count != 2 || $0.contains { !(0 ... 1_000_000).contains($0) } })
            {
                throw Self.refuse("band plan \(bandPlan)")
            }
            // With a hop as long as the window, the periodic Hann window's envelope is zero
            // at the start of each frame, and `torch.istft` refuses it.
            // With an odd FFT size, the padding of half a window on each side is not a whole number of samples,
            // and the frame count of this transform can be one more than that of `torch.stft`.
            if !(1 ... 768_000).contains(sampleRate) || !(2 ... 1_048_576).contains(nFFT)
                || !nFFT.isMultiple(of: 2) || !(1 ..< nFFT).contains(hopLength)
            {
                throw Self.refuse("sample rate \(sampleRate), FFT size \(nFFT), hop \(hopLength)")
            }
            if !correctionBound.isFinite {
                throw Self.refuse("correction bound \(correctionBound)")
            }
            // Check the durations before `windowSamples` converts them to whole samples.
            if !chunkSeconds.isFinite || !overlapSeconds.isFinite || chunkSeconds <= 0 || chunkSeconds > 3_600
                || overlapSeconds < 0 || overlapSeconds > chunkSeconds || windowSamples.chunk < 1
            {
                throw Self.refuse("windows of \(chunkSeconds) s that overlap by \(overlapSeconds) s")
            }
            try validateVoices()
        }

        /// Checks the fields for a choice of voices against each other, as `model.py` does.
        private func validateVoices() throws {
            if voices.twoStemVocals != voices.vocalsGatedBranch || (voices.vocalsGatedBranch && !voices.policyKnob) {
                throw Self.refuse("a vocals branch without the fields that it needs")
            }
            let hasVocalsSetting =
                voices.vocalsRefineBlocks != 0 || voices.stereoCrossChannel || voices.vocalsChunkSeconds != 0
            if voices.vocalsRefineBlocks < 0 || (hasVocalsSetting && !voices.vocalsGatedBranch) {
                throw Self.refuse("settings for a vocals branch that the checkpoint does not have")
            }
            if voices.vocalsChunkSeconds != 0,
                voices.vocalsChunkSeconds * Double(sampleRate) < Double(nFFT)
                    || overlapSeconds > voices.vocalsChunkSeconds / 2
            {
                throw Self.refuse("vocals windows of \(voices.vocalsChunkSeconds) s")
            }
        }

        /// The number of frequency bins in one frame of the spectrum.
        var bins: Int { nFFT / 2 + 1 }

        /// The bin range of each band.
        /// The bands cover every bin once, as `band_edges` in Inworld's `model.py` computes them.
        var bandEdges: [Range<Int>] {
            let hzPerBin = Double(sampleRate) / Double(nFFT)
            var edges: [Range<Int>] = []
            var start = 0
            for pair in bandPlan {
                // Python's round() rounds halves to even.
                let width = max(1, Int((Double(pair[0]) / hzPerBin).rounded(.toNearestOrEven)))
                let upto = min(bins, Int((Double(pair[1]) / hzPerBin).rounded(.toNearestOrEven)))
                while start < upto {
                    let end = min(start + width, upto)
                    edges.append(start ..< end)
                    start = end
                }
            }
            if start < bins {
                edges.append(start ..< bins)
            }
            return edges
        }

        /// The window and its crossfade in samples, as `window_samples` in `model.py` computes them.
        /// The crossfade is at most half of the window.
        var windowSamples: (chunk: Int, overlap: Int) {
            let chunk = Int(chunkSeconds * Double(sampleRate))
            return (chunk, min(Int(overlapSeconds * Double(sampleRate)), chunk / 2))
        }
    }
#endif
