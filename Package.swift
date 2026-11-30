// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SlotRecluster",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SlotRecluster", targets: ["SlotRecluster"]),
    ],
    targets: [
        .target(name: "SlotRecluster"),
        .testTarget(name: "SlotReclusterTests", dependencies: ["SlotRecluster"]),
    ]
)
