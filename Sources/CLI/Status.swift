import AnySoundIsolator
import ArgumentParser

struct Status: CancellableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Check that the model can run and has its assets, without downloading."
    )

    @OptionGroup(title: "Model Options") var model: ModelOptions

    @concurrent func execute() async throws {
        try Task.checkCancellation()
        let isolator = model.isolator()
        // A model without its files is unavailable, and it returns a request for them.
        let request = try await isolator.assetInstallationRequest()
        try Task.checkCancellation()
        if request != nil {
            print("assets not installed")
        } else {
            print(isolator.isAvailable ? "available" : "unavailable")
        }
    }
}
