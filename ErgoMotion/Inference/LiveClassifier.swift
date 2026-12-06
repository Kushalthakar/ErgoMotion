//
//  LiveClassifier.swift — on-device inference.
//  Sliding 2.56 s windows (50 % overlap) → 45 features → model → class probabilities.
//
//  Engine:
//   • CoreML (default): the compiled ErgoMotionRF / ErgoMotionLR models exported by the
//     trainer with CreateML. Xcode compiles X.mlmodel → X.mlmodelc into the app bundle.
//   • Swift fallback: the from-scratch Random Forest / Logistic Regression (ErgoModels.json),
//     used only if the CoreML models are missing.
//

import Foundation
import CoreML

enum ModelChoice: String, CaseIterable, Identifiable, Sendable {
    case randomForest, logisticRegression
    var id: String { rawValue }
    var title: String { self == .randomForest ? "Random Forest" : "Logistic Reg." }
    /// Bundled CoreML model name.
    var coreMLName: String { self == .randomForest ? "ErgoMotionRF" : "ErgoMotionLR" }
}

struct LivePrediction: Sendable {
    var label: String
    var probabilities: [String: Double]
    var confidence: Double
    var latencyMs: Double
    var features: [Double]
    /// True when sitting vs standing came from the thigh angle (real iPhone in a pocket).
    var usedThighAngle = false
    /// The model that made this prediction.
    var model: ModelChoice = .randomForest
    /// The true posture when it is known (demo mode replays labelled UCI-HAR recordings).
    var truth: String? = nil
}

/// Thread-safe by design: shared state is guarded by `lock`; the sliding window is only
/// touched on the sensor queue.
final class LiveClassifier: @unchecked Sendable {
    /// Compiled CoreML models found in the app bundle (filled by `loadCoreMLModels()`).
    private var _coreMLModels: [ModelChoice: MLModel] = [:]
    private var coreMLModels: [ModelChoice: MLModel] { lock.withLock { _coreMLModels } }
    private var _bundle: ModelBundle?
    private var window: [MotionSample] = []
    private var samplesSinceWindow = 0
    private let lock = NSLock()
    private var _choice: ModelChoice = .randomForest
    private var _pocketMode = false

    /// Loads the compiled CoreML models. Call it off the main thread: it reads from disk.
    func loadCoreMLModels() {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly   // tree and linear models run on the CPU
        var models: [ModelChoice: MLModel] = [:]
        for choice in ModelChoice.allCases {
            if let url = Bundle.main.url(forResource: choice.coreMLName, withExtension: "mlmodelc"),
               let model = try? MLModel(contentsOf: url, configuration: config) {
                models[choice] = model
            }
        }
        lock.withLock { _coreMLModels = models }
    }

    /// True when the CoreML models are bundled (the normal, deployed configuration).
    var usesCoreML: Bool { !coreMLModels.isEmpty }
    var engineName: String { usesCoreML ? "CoreML" : "Swift (from scratch)" }

    var bundle: ModelBundle? { lock.withLock { _bundle } }
    func install(_ bundle: ModelBundle) { lock.withLock { _bundle = bundle } }

    var available: [ModelChoice] {
        usesCoreML ? ModelChoice.allCases.filter { coreMLModels[$0] != nil }
                   : (bundle == nil ? [] : ModelChoice.allCases)
    }

    var choice: ModelChoice {
        get { lock.withLock { _choice } }
        set { lock.withLock { _choice = newValue } }
    }

    /// On for the iPhone's real sensors (phone in a trouser pocket), off for UCI-HAR replay.
    var pocketMode: Bool {
        get { lock.withLock { _pocketMode } }
        set { lock.withLock { _pocketMode = newValue } }
    }

    func reset() { window.removeAll(keepingCapacity: true); samplesSinceWindow = 0 }

    /// Feed one 50 Hz sample; returns a prediction every hop (1.28 s).
    func ingest(_ sample: MotionSample) -> LivePrediction? {
        window.append(sample)
        if window.count > FeatureExtractor.windowSize { window.removeFirst() }
        samplesSinceWindow += 1
        guard window.count == FeatureExtractor.windowSize,
              samplesSinceWindow >= FeatureExtractor.hopSize else { return nil }
        samplesSinceWindow = 0
        return classify(FeatureExtractor.features(from: window))
    }

    func classify(_ features: [Double]) -> LivePrediction? {
        let start = CFAbsoluteTimeGetCurrent()
        let usedModel = choice          // read once, so the label matches the model used
        let raw: [String: Double]?
        if let model = coreMLModels[usedModel] {
            raw = predictCoreML(model, features)
        } else if let bundle {
            let p = usedModel == .randomForest ? bundle.randomForest.predictProbabilities(features)
                                            : bundle.logisticRegression.predictProbabilities(features)
            raw = Dictionary(uniqueKeysWithValues: zip(bundle.classes, p))
        } else {
            raw = nil
        }
        guard var probabilities = raw else { return nil }
        let pocket = pocketMode
        if pocket { probabilities = Self.pocketCorrected(probabilities, features: features) }
        guard let best = probabilities.max(by: { $0.value < $1.value }) else { return nil }
        return LivePrediction(label: best.key, probabilities: probabilities, confidence: best.value,
                              latencyMs: (CFAbsoluteTimeGetCurrent() - start) * 1000, features: features,
                              usedThighAngle: pocket, model: usedModel)
    }

    // MARK: Pocket placement (domain adaptation)

    /// UCI-HAR was recorded with the phone on the WAIST, where the torso is upright both when
    /// sitting and standing, so the model separates them by small sideways tilts. In a trouser
    /// POCKET those tilts depend on how the phone sits in the pocket, not on posture. But the
    /// phone now follows the THIGH: vertical when standing, near horizontal when sitting.
    /// So with real sensors the model decides moving vs still (this transfers well), and for
    /// the still share the thigh angle decides sitting vs standing (works upside down too).
    static let tiltIndex = FeatureExtractor.featureNames.firstIndex(of: "gravity_tiltAngle")
    static let sittingThighAngle = 50.0 * Double.pi / 180   // thigh this far from vertical = sitting

    static func pocketCorrected(_ p: [String: Double], features: [Double]) -> [String: Double] {
        guard let i = tiltIndex, i < features.count else { return p }
        let tilt = features[i]                              // angle between gravity and the phone's long axis
        let thigh = min(tilt, Double.pi - tilt)             // fold: phone may be upside down in the pocket
        let sittingShare = 1 / (1 + exp(-(thigh - sittingThighAngle) / (6 * Double.pi / 180)))
        let active = p["active"] ?? 0
        return ["active": active,
                "sitting": (1 - active) * sittingShare,
                "standing": (1 - active) * (1 - sittingShare)]
    }

    /// CoreML inference: feature dictionary in → label + class probabilities out.
    private func predictCoreML(_ model: MLModel, _ features: [Double]) -> [String: Double]? {
        let inputs = Dictionary(uniqueKeysWithValues: zip(FeatureExtractor.featureNames,
                                                          features.map { MLFeatureValue(double: $0) }))
        guard let provider = try? MLDictionaryFeatureProvider(dictionary: inputs),
              let output = try? model.prediction(from: provider) else { return nil }
        let description = model.modelDescription
        if let name = description.predictedProbabilitiesName,
           let dict = output.featureValue(for: name)?.dictionaryValue {
            var result: [String: Double] = [:]
            for (key, value) in dict { if let key = key as? String { result[key] = value.doubleValue } }
            if !result.isEmpty { return result }
        }
        let label = output.featureValue(for: description.predictedFeatureName ?? "label")?.stringValue
        return label.map { [$0: 1.0] }
    }
}
