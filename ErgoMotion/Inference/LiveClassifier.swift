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
    var coreMLName: String { self == .randomForest ? "ErgoMotionRF" : "ErgoMotionLR" }
}

struct LivePrediction: Sendable {
    var label: String
    var probabilities: [String: Double]
    var confidence: Double
    var latencyMs: Double
    var features: [Double]
    var usedThighAngle = false
    var model: ModelChoice = .randomForest
    var truth: String? = nil
}

final class LiveClassifier: @unchecked Sendable {
    private var _coreMLModels: [ModelChoice: MLModel] = [:]
    private var coreMLModels: [ModelChoice: MLModel] { lock.withLock { _coreMLModels } }
    private var _bundle: ModelBundle?
    private var window: [MotionSample] = []
    private var samplesSinceWindow = 0
    private let lock = NSLock()
    private var _choice: ModelChoice = .randomForest
    private var _pocketMode = false

    func loadCoreMLModels() {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        var models: [ModelChoice: MLModel] = [:]
        for choice in ModelChoice.allCases {
            if let url = Bundle.main.url(forResource: choice.coreMLName, withExtension: "mlmodelc"),
               let model = try? MLModel(contentsOf: url, configuration: config) {
                models[choice] = model
            }
        }
        lock.withLock { _coreMLModels = models }
    }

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

    var pocketMode: Bool {
        get { lock.withLock { _pocketMode } }
        set { lock.withLock { _pocketMode = newValue } }
    }

    func reset() { window.removeAll(keepingCapacity: true); samplesSinceWindow = 0 }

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
        let usedModel = choice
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

    static let tiltIndex = FeatureExtractor.featureNames.firstIndex(of: "gravity_tiltAngle")
    static let sittingThighAngle = 50.0 * Double.pi / 180

    static func pocketCorrected(_ p: [String: Double], features: [Double]) -> [String: Double] {
        guard let i = tiltIndex, i < features.count else { return p }
        let tilt = features[i]
        let thigh = min(tilt, Double.pi - tilt)
        let sittingShare = 1 / (1 + exp(-(thigh - sittingThighAngle) / (6 * Double.pi / 180)))
        let active = p["active"] ?? 0
        return ["active": active,
                "sitting": (1 - active) * sittingShare,
                "standing": (1 - active) * (1 - sittingShare)]
    }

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
