// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "FirstAnswer",
    platforms: [.macOS("15.0")],
    dependencies: [.package(name: "Violetto", path: "../..")],
    targets: [
        .executableTarget(name: "FirstAnswer", dependencies: [
            .product(name: "ViolettoCoreML", package: "Violetto")
        ])
    ]
)
