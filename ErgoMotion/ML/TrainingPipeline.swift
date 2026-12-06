//
//  TrainingPipeline.swift — the complete training + evaluation procedure.
//  Run by the macOS trainer on UCI-HAR (21 training subjects, 9 test subjects):
//
//   1. stratified k-fold cross-validation of both models on the training set
//   2. fit the final Random Forest and Logistic Regression on all training data
//   3. evaluate on a held-out, subject-disjoint test set
//   4. McNemar's test, OOB accuracy, Gini feature importance, loss curve
//

import Foundation

public struct LabeledData: Sendable {
    public var x: [[Double]]
    public var y: [Int]
    public init(x: [[Double]] = [], y: [Int] = []) { self.x = x; self.y = y }
    public mutating func append(_ other: LabeledData) { x += other.x; y += other.y }
}

public struct TrainingOutcome: Sendable {
    public var bundle: ModelBundle
    public var report: ModelMetricsReport
}

public enum TrainingPipeline {
    public static let classes = ["active", "sitting", "standing"]

    /// `progress(step, fraction)` is called from the training thread.
    public static func run(train: LabeledData, test: LabeledData, dataset: String,
                           rf: RandomForest.Parameters = .init(),
                           lr: LogisticRegression.Parameters = .init(),
                           folds: Int = 5,
                           progress: (String, Double) -> Void = { _, _ in }) -> TrainingOutcome {
        let k = classes.count

        progress("Cross-validating Random Forest (\(folds) folds)", 0.10)
        let rfCV = Evaluation.crossValidate(x: train.x, y: train.y, k: folds) {
            RandomForest(x: $0, y: $1, classCount: k, parameters: rf)
        }
        progress("Cross-validating Logistic Regression (\(folds) folds)", 0.45)
        let lrCV = Evaluation.crossValidate(x: train.x, y: train.y, k: folds) {
            LogisticRegression(x: $0, y: $1, classCount: k, parameters: lr)
        }

        progress("Training final Random Forest", 0.65)
        var start = Date()
        let forest = RandomForest(x: train.x, y: train.y, classCount: k, parameters: rf)
        let rfSeconds = Date().timeIntervalSince(start)

        progress("Training final Logistic Regression", 0.80)
        start = Date()
        let logistic = LogisticRegression(x: train.x, y: train.y, classCount: k, parameters: lr)
        let lrSeconds = Date().timeIntervalSince(start)

        progress("Evaluating on held-out people", 0.95)
        let (rfEval, rfPred) = Evaluation.evaluate(id: "rf", name: "RF · Swift", model: forest, x: test.x, y: test.y,
                                                   classes: classes, trainingSeconds: rfSeconds, cvAccuracies: rfCV)
        let (lrEval, lrPred) = Evaluation.evaluate(id: "lr", name: "LR · Swift", model: logistic, x: test.x, y: test.y,
                                                   classes: classes, trainingSeconds: lrSeconds, cvAccuracies: lrCV)
        let importance = zip(FeatureExtractor.featureNames, forest.featureImportance)
            .map { FeatureScore(name: $0, importance: $1) }
            .sorted { $0.importance > $1.importance }

        let report = ModelMetricsReport(
            generatedAt: Date(), dataset: dataset,
            trainSamples: train.x.count, testSamples: test.x.count,
            featureCount: FeatureExtractor.featureCount, classes: classes,
            models: [rfEval, lrEval],
            mcnemar: Evaluation.mcnemar(truth: test.y, reference: rfPred, challenger: lrPred,
                                        referenceName: "RF · Swift", challengerName: "LR · Swift"),
            randomForestOOBAccuracy: forest.outOfBagAccuracy,
            featureImportance: Array(importance.prefix(15)),
            logisticLossHistory: logistic.lossHistory)
        let bundle = ModelBundle(trainedOn: dataset, featureNames: FeatureExtractor.featureNames, classes: classes,
                                 randomForest: forest, logisticRegression: logistic)
        progress("Done", 1)
        return TrainingOutcome(bundle: bundle, report: report)
    }
}
