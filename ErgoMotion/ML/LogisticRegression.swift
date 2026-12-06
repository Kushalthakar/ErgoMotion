//
//  LogisticRegression.swift — multinomial (softmax) logistic regression.
//
//  p(k | x) = softmax(W x + b)_k
//  Loss    = −(1/n) Σ log p(y_i | x_i) + (λ/2)‖W‖²      (cross-entropy + L2)
//  ∇W_k    = (1/m) Σ (p_k − 1[y = k]) x + λ W_k
//  Trained with mini-batch gradient descent and a decaying learning rate on
//  standardised features. This is the linear baseline for the random forest.
//

import Foundation

public struct LogisticRegression: Codable, Sendable, ProbabilisticClassifier {
    public struct Parameters: Codable, Sendable {
        public var learningRate: Double
        public var epochs: Int
        public var l2: Double
        public var batchSize: Int
        public var seed: UInt64

        public init(learningRate: Double = 0.1, epochs: Int = 150, l2: Double = 1e-3,
                    batchSize: Int = 64, seed: UInt64 = 7) {
            self.learningRate = learningRate; self.epochs = epochs; self.l2 = l2
            self.batchSize = batchSize; self.seed = seed
        }
    }

    public let classCount: Int
    public let scaler: Standardizer
    public private(set) var weights: [[Double]]   // [class][feature]
    public private(set) var bias: [Double]
    /// Mean training cross-entropy per epoch (for the learning-curve chart).
    public private(set) var lossHistory: [Double]

    public init(x: [[Double]], y: [Int], classCount: Int, parameters: Parameters = .init()) {
        let scaler = Standardizer(fitting: x)
        let xs = x.map { scaler.transform($0) }
        let n = xs.count, d = xs.first?.count ?? 0, k = classCount

        var w = [[Double]](repeating: [Double](repeating: 0, count: d), count: k)
        var b = [Double](repeating: 0, count: k)
        var rng = SeededGenerator(seed: parameters.seed)
        var order = Array(0..<n)
        var history: [Double] = []

        for epoch in 0..<parameters.epochs {
            let lr = parameters.learningRate / (1 + 0.02 * Double(epoch))
            order.shuffle(using: &rng)
            var epochLoss = 0.0
            for start in stride(from: 0, to: n, by: parameters.batchSize) {
                let batch = order[start..<min(start + parameters.batchSize, n)]
                var gw = [[Double]](repeating: [Double](repeating: 0, count: d), count: k)
                var gb = [Double](repeating: 0, count: k)
                for i in batch {
                    let p = MLMath.softmax((0..<k).map { b[$0] + MLMath.dot(w[$0], xs[i]) })
                    epochLoss -= log(max(p[y[i]], 1e-12))
                    for c in 0..<k {
                        let g = p[c] - (c == y[i] ? 1 : 0)
                        gb[c] += g
                        for j in 0..<d { gw[c][j] += g * xs[i][j] }
                    }
                }
                let m = Double(batch.count)
                for c in 0..<k {
                    b[c] -= lr * gb[c] / m
                    for j in 0..<d { w[c][j] -= lr * (gw[c][j] / m + parameters.l2 * w[c][j]) }
                }
            }
            history.append(epochLoss / Double(max(1, n)))
        }

        self.classCount = k
        self.scaler = scaler
        self.weights = w
        self.bias = b
        self.lossHistory = history
    }

    public func predictProbabilities(_ row: [Double]) -> [Double] {
        let xs = scaler.transform(row)
        return MLMath.softmax((0..<classCount).map { bias[$0] + MLMath.dot(weights[$0], xs) })
    }
}
