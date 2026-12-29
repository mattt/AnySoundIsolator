#if MLX
    // A normal import, as an app has. A testable import would add the internal initializer for tests.
    import AnySoundIsolator
    import Testing

    /// The calls of the public initializer that an app can write. The compiler does most of the check.
    @Suite struct InworldInitializerTests {
        @Test func eachArgumentCanBeLeftOut() {
            let standard = InworldSoundIsolationModel()
            #expect(standard.assets == .builtIn && standard.policy == nil)
            let version1 = InworldSoundIsolationModel(assets: .builtIn)
            #expect(version1.assets == .builtIn && version1.policy == nil)
            let version1_5 = InworldSoundIsolationModel(assets: .builtInV1_5, policy: .both)
            #expect(version1_5.assets == .builtInV1_5 && version1_5.policy == .both)
            let policyOnly = InworldSoundIsolationModel(policy: .foreground)
            #expect(policyOnly.assets == .builtIn && policyOnly.policy == .foreground)
        }
    }
#endif
