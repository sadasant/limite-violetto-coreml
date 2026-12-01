// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Violetto",
    platforms: [.macOS("15.0")],
    products: [
        .library(name: "ViolettoTokenizer", targets: ["ViolettoTokenizer"]),
        .library(name: "ViolettoCoreML", targets: ["ViolettoCoreML"]),
        .executable(name: "violetto", targets: ["ViolettoCLI"]),
    ],
    targets: [
        .target(name: "ViolettoTokenizer"),
        .target(name: "ViolettoCoreML", dependencies: ["ViolettoTokenizer"]),
        .executableTarget(name: "ViolettoCLI", dependencies: ["ViolettoCoreML"]),
        .testTarget(name: "ViolettoCoreMLTests", dependencies: ["ViolettoCoreML"]),
        .testTarget(
            name: "ViolettoTokenizerTests",
            dependencies: ["ViolettoTokenizer"],
            resources: [.copy("Fixtures/upstream-parity.json")]
        ),
    ]
)
