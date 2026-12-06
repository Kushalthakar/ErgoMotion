// swift-tools-version:5.9
//
// macOS trainer for ErgoMotion (real UCI-HAR dataset).
// Open this file in Xcode, pick the "ergo-trainer" scheme + "My Mac",
// set the arguments in Edit Scheme ▸ Run ▸ Arguments, then Run (see README).
// It reuses the app's own ML code in ErgoMotion/ML, so training and
// on-device inference share exactly the same features and models.

import PackageDescription

let package = Package(
    name: "ErgoTrainer",
    platforms: [.macOS(.v13)],
    products: [
        .executable(name: "ergo-trainer", targets: ["ErgoTrainer"])
    ],
    targets: [
        .target(name: "ErgoFeatures", path: "ErgoMotion/ML"),
        .executableTarget(name: "ErgoTrainer", dependencies: ["ErgoFeatures"], path: "Trainer")
    ]
)
