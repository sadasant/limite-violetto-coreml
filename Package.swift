// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Violetto",
    products: [.library(name: "ViolettoTokenizer", targets: ["ViolettoTokenizer"])],
    targets: [
        .target(name: "ViolettoTokenizer"),
        .testTarget(
            name: "ViolettoTokenizerTests",
            dependencies: ["ViolettoTokenizer"],
            resources: [.copy("Fixtures/upstream-parity.json")]
        ),
    ]
)
