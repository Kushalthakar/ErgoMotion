//
//  ModelBundle.swift — serialised models + evaluation report.
//
//  ErgoModels.json   : the trained Random Forest and Logistic Regression
//                      (loaded by the app for on-device inference).
//  ModelMetrics.json : held-out evaluation report shown in the Models tab.
//

import Foundation

public struct ModelBundle: Codable, Sendable {
    public var formatVersion: Int
    public var trainedOn: String
    public var createdAt: Date
    public var featureNames: [String]
    public var classes: [String]
    public var randomForest: RandomForest
    public var logisticRegression: LogisticRegression

    public init(trainedOn: String, featureNames: [String], classes: [String],
                randomForest: RandomForest, logisticRegression: LogisticRegression) {
        self.formatVersion = 1; self.trainedOn = trainedOn; self.createdAt = Date()
        self.featureNames = featureNames; self.classes = classes
        self.randomForest = randomForest; self.logisticRegression = logisticRegression
    }

    public static func load(from url: URL) throws -> ModelBundle {
        try JSONCoding.decoder.decode(ModelBundle.self, from: Data(contentsOf: url))
    }

    public func write(to url: URL) throws {
        try JSONCoding.encoder(pretty: false).encode(self).write(to: url)
    }
}

public struct ClassMetrics: Codable, Sendable, Hashable {
    public var label: String
    public var precision: Double
    public var recall: Double
    public var f1: Double
    public var support: Int
}

public struct ModelEvaluation: Codable, Sendable, Identifiable, Hashable {
    public var id: String
    public var name: String
    public var accuracy: Double
    public var macroF1: Double
    public var trainingSeconds: Double
    public var meanInferenceMicros: Double
    public var crossValidationAccuracies: [Double]
    public var perClass: [ClassMetrics]
    public var confusion: [[Int]]
}

public struct McNemarResult: Codable, Sendable, Hashable {
    public var reference: String
    public var challenger: String
    public var b: Int
    public var c: Int
    public var chiSquared: Double
    public var pValue: Double
}

public struct FeatureScore: Codable, Sendable, Hashable, Identifiable {
    public var name: String
    public var importance: Double
    public var id: String { name }
    public init(name: String, importance: Double) { self.name = name; self.importance = importance }
}

public struct ModelMetricsReport: Codable, Sendable {
    public var generatedAt: Date
    public var dataset: String
    public var trainSamples: Int
    public var testSamples: Int
    public var featureCount: Int
    public var classes: [String]
    public var models: [ModelEvaluation]
    /// From-scratch Swift RF vs LR.
    public var mcnemar: McNemarResult?
    /// Deployed CoreML RF vs LR (set by the macOS trainer).
    public var coreMLMcnemar: McNemarResult? = nil
    public var randomForestOOBAccuracy: Double?
    /// Top Gini importances (Random Forest).
    public var featureImportance: [FeatureScore]
    /// Logistic-regression training loss per epoch.
    public var logisticLossHistory: [Double]

    public init(generatedAt: Date, dataset: String, trainSamples: Int, testSamples: Int,
                featureCount: Int, classes: [String], models: [ModelEvaluation], mcnemar: McNemarResult?,
                randomForestOOBAccuracy: Double?, featureImportance: [FeatureScore], logisticLossHistory: [Double]) {
        self.generatedAt = generatedAt; self.dataset = dataset; self.trainSamples = trainSamples
        self.testSamples = testSamples; self.featureCount = featureCount; self.classes = classes
        self.models = models; self.mcnemar = mcnemar; self.randomForestOOBAccuracy = randomForestOOBAccuracy
        self.featureImportance = featureImportance; self.logisticLossHistory = logisticLossHistory
    }

    public static func load(from url: URL) throws -> ModelMetricsReport {
        try JSONCoding.decoder.decode(ModelMetricsReport.self, from: Data(contentsOf: url))
    }
}

public enum JSONCoding {
    public static var decoder: JSONDecoder {
        let d = JSONDecoder(); d.dateDecodingStrategy = .iso8601; return d
    }
    public static func encoder(pretty: Bool = true) -> JSONEncoder {
        let e = JSONEncoder()
        e.dateEncodingStrategy = .iso8601
        if pretty { e.outputFormatting = [.prettyPrinted, .sortedKeys] }
        return e
    }
}
