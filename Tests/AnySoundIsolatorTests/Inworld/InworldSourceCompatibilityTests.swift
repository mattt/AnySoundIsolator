#if MLX
    // A normal import, as an app has. A testable import would add the internal initializer for tests.
    import AnySoundIsolator
    import Testing

    /// Uses of the public API that compiled with version 0.2.0. The compiler does the check.
    @Suite struct InworldSourceCompatibilityTests {
        /// A reference to the initializer without its labels means the one with a single parameter.
        @Test func initializerReferenceIsNotAmbiguous() {
            let make = InworldSoundIsolationModel.init
            #expect(make(.builtIn).policy == nil)
            let makeWithLabel = InworldSoundIsolationModel.init(assets:)
            #expect(makeWithLabel(.builtIn).assets == .builtIn)
        }
    }
#endif
