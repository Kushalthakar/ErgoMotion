//
//  Evaluation.swift — metrics, stratified k-fold cross-validation, McNemar's test.
//

import Foundation

public enum Evaluation {
    /// confusion[actual][predicted]
    public static func confusionMatrix(truth: [Int], predicted: [Int], classCount: Int) -> [[Int]] {
        var m = [[Int]](repeating: [Int](repeating: 0, count: classCount), count: classCount)
        for (t, p) in zip(truth, predicted) { m[t][p] += 1 }
        return m
    }

    public static func accuracy(truth: [Int], predicted: [Int]) -> Double {
        guard !truth.isEmpty else { return 0 }
        return Double(zip(truth, predicted).filter { $0 == $1 }.count) / Double(truth.count)
    }

    public static func perClass(confusion m: [[Int]], classes: [String]) -> [ClassMetrics] {
        classes.indices.map { i in
            let tp = Double(m[i][i])
            let support = m[i].reduce(0, +)
            let predicted = m.reduce(0) { $0 + $1[i] }
            let precision = predicted > 0 ? tp / Double(predicted) : 0
            let recall = support > 0 ? tp / Double(support) : 0
            let f1 = precision + recall > 0 ? 2 * precision * recall / (precision + recall) : 0
            return ClassMetrics(label: classes[i], precision: precision, recall: recall, f1: f1, support: support)
        }
    }

    /// Full evaluation of one model on a labelled test set.
    public static func evaluate(id: String, name: String, model: ProbabilisticClassifier,
                                x: [[Double]], y: [Int], classes: [String],
                                trainingSeconds: Double, cvAccuracies: [Double] = []) -> (ModelEvaluation, [Int]) {
        let start = Date()
        let predicted = model.predict(x)
        let micros = Date().timeIntervalSince(start) * 1_000_000 / Double(max(1, x.count))
        let eval = evaluate(id: id, name: name, predicted: predicted, y: y, classes: classes,
                            trainingSeconds: trainingSeconds, micros: micros, cvAccuracies: cvAccuracies)
        return (eval, predicted)
    }

    /// Evaluation from precomputed predictions (e.g. a CoreML model).
    public static func evaluate(id: String, name: String, predicted: [Int], y: [Int], classes: [String],
                                trainingSeconds: Double, micros: Double, cvAccuracies: [Double] = []) -> ModelEvaluation {
        let cm = confusionMatrix(truth: y, predicted: predicted, classCount: classes.count)
        let pc = perClass(confusion: cm, classes: classes)
        return ModelEvaluation(id: id, name: name,
                               accuracy: accuracy(truth: y, predicted: predicted),
                               macroF1: pc.map(\.f1).reduce(0, +) / Double(max(1, pc.count)),
                               trainingSeconds: trainingSeconds, meanInferenceMicros: micros,
                               crossValidationAccuracies: cvAccuracies,
                               perClass: pc, confusion: cm)
    }

    /// Stratified folds: each fold keeps the overall class proportions.
    public static func stratifiedFolds(labels: [Int], k: Int, seed: UInt64 = 1) -> [[Int]] {
        var rng = SeededGenerator(seed: seed)
        var folds = [[Int]](repeating: [], count: k)
        let byClass = Dictionary(grouping: labels.indices, by: { labels[$0] })
        for key in byClass.keys.sorted() {
            var idx = byClass[key]!
            idx.shuffle(using: &rng)
            for (n, i) in idx.enumerated() { folds[n % k].append(i) }
        }
        return folds
    }

    /// Returns the validation accuracy of each fold.
    public static func crossValidate(x: [[Double]], y: [Int], k: Int = 5, seed: UInt64 = 1,
                                     train: ([[Double]], [Int]) -> ProbabilisticClassifier) -> [Double] {
        let folds = stratifiedFolds(labels: y, k: k, seed: seed)
        return folds.indices.map { f in
            let validation = Set(folds[f])
            let trainIdx = x.indices.filter { !validation.contains($0) }
            let model = train(trainIdx.map { x[$0] }, trainIdx.map { y[$0] })
            let preds = folds[f].map { model.predict(x[$0]) }
            return accuracy(truth: folds[f].map { y[$0] }, predicted: preds)
        }
    }

    /// Continuity-corrected McNemar test on paired predictions.
    public static func mcnemar(truth: [Int], reference: [Int], challenger: [Int],
                               referenceName: String, challengerName: String) -> McNemarResult {
        var b = 0, c = 0
        for i in truth.indices {
            let r = reference[i] == truth[i], ch = challenger[i] == truth[i]
            if r && !ch { b += 1 }
            if !r && ch { c += 1 }
        }
        let chi2 = b + c > 0 ? pow(Double(abs(b - c)) - 1, 2) / Double(b + c) : 0
        return McNemarResult(reference: referenceName, challenger: challengerName,
                             b: b, c: c, chiSquared: chi2, pValue: erfc((chi2 / 2).squareRoot()))
    }
}
