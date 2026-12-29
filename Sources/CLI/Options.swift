import AnySoundIsolator
import ArgumentParser

enum Engine: String, CaseIterable, ExpressibleByArgument {
    case system
    #if MLX
        case inworld
        case inworldV1_5 = "inworld-v1.5"
    #endif
}

/// Options that select a sound isolation model.
struct ModelOptions: ParsableArguments {
    #if MLX
        @Option(help: "The sound isolation model. Install the file of an inworld model with the prepare subcommand.")
        var model: Engine = .system

        @Option(
            help: """
                Whose voice the inworld-v1.5 model keeps: the main speaker (foreground) or everyone who talks (both). \
                (default: foreground)
                """
        )
        var voicePolicy: InworldSoundIsolationModel.Policy?
    #else
        @Option(help: "The sound isolation model. A build with the MLX trait adds the inworld models.")
        var model: Engine = .system
    #endif

    @Option(help: "The quality of the system model.")
    var quality: SystemSoundIsolationModel.Quality = .high

    #if MLX
        func validate() throws {
            if voicePolicy != nil && model != .inworldV1_5 {
                throw ValidationError("--voice-policy needs --model inworld-v1.5.")
            }
        }
    #endif

    func isolator() -> SoundIsolator {
        switch model {
        case .system:
            SoundIsolator(model: SystemSoundIsolationModel(quality: quality))
        #if MLX
            case .inworld:
                SoundIsolator(model: InworldSoundIsolationModel())
            case .inworldV1_5:
                SoundIsolator(
                    model: InworldSoundIsolationModel(assets: .builtInV1_5, policy: voicePolicy ?? .foreground)
                )
        #endif
        }
    }
}

extension SystemSoundIsolationModel.Quality: ExpressibleByArgument {
    public init?(argument: String) {
        switch argument {
        case "high": self = .high
        case "standard": self = .standard
        default: return nil
        }
    }

    public static var allValueStrings: [String] { ["high", "standard"] }
}

#if MLX
    extension InworldSoundIsolationModel.Policy: ExpressibleByArgument {
        public init?(argument: String) {
            switch argument {
            case "foreground": self = .foreground
            case "both": self = .both
            default: return nil
            }
        }

        public static var allValueStrings: [String] { ["foreground", "both"] }
    }
#endif

extension IsolationOptions.ChannelPolicy: ExpressibleByArgument {
    public init?(argument: String) {
        switch argument {
        case "downmix": self = .downmix
        case "perChannel": self = .perChannel
        default: return nil
        }
    }

    public static var allValueStrings: [String] { ["downmix", "perChannel"] }
}
