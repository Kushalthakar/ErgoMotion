//
//  RandomForest.swift — bagged ensemble of Gini decision trees.
//
//  • Each tree is trained on a bootstrap sample (n draws with replacement).
//  • Each split considers only √d random features (decorrelates the trees).
//  • Prediction = mean of the trees' class distributions (soft voting).
//  • Out-of-bag (OOB) accuracy: every sample is scored only by trees that did
//    not see it — a free validation estimate.
//  • Feature importance = mean decrease in Gini impurity, normalised per tree.
//

import Foundation

public struct RandomForest: Codable, Sendable, ProbabilisticClassifier {
    public struct Parameters: Codable, Sendable {
        public var treeCount: Int
        public var maxDepth: Int
        public var minSamplesSplit: Int
        public var minSamplesLeaf: Int
        public var maxFeatures: Int?
        public var seed: UInt64

        public init(treeCount: Int = 100, maxDepth: Int = 12, minSamplesSplit: Int = 4,
                    minSamplesLeaf: Int = 2, maxFeatures: Int? = nil, seed: UInt64 = 42) {
            self.treeCount = treeCount; self.maxDepth = maxDepth; self.minSamplesSplit = minSamplesSplit
            self.minSamplesLeaf = minSamplesLeaf; self.maxFeatures = maxFeatures; self.seed = seed
        }
    }

    public let classCount: Int
    public let parameters: Parameters
    public private(set) var trees: [DecisionTree]
    public private(set) var outOfBagAccuracy: Double?

    public init(x: [[Double]], y: [Int], classCount: Int, parameters: Parameters = .init()) {
        let n = x.count
        let d = x.first?.count ?? 0
        let mtry = parameters.maxFeatures ?? max(1, Int(Double(d).squareRoot().rounded()))
        let treeParams = DecisionTree.Parameters(maxDepth: parameters.maxDepth,
                                                 minSamplesSplit: parameters.minSamplesSplit,
                                                 minSamplesLeaf: parameters.minSamplesLeaf,
                                                 maxFeatures: mtry)

        // Trees are independent → grow them in parallel, each with its own seed.
        let count = parameters.treeCount
        let slots = UnsafeMutablePointer<(tree: DecisionTree, inBag: [Bool])?>.allocate(capacity: count)
        slots.initialize(repeating: nil, count: count)
        defer { slots.deinitialize(count: count); slots.deallocate() }
        DispatchQueue.concurrentPerform(iterations: count) { t in
            var rng = SeededGenerator(seed: parameters.seed &+ UInt64(t) &* 0x9E37_79B9)
            let sample = (0..<n).map { _ in Int.random(in: 0..<n, using: &rng) }
            var inBag = [Bool](repeating: false, count: n)
            for i in sample { inBag[i] = true }
            let tree = DecisionTree(x: x, y: y, indices: sample, classCount: classCount,
                                    parameters: treeParams, rng: &rng)
            slots[t] = (tree, inBag)   // each iteration owns a distinct slot
        }
        let forest = (0..<count).compactMap { slots[$0] }

        // Out-of-bag estimate.
        var votes = [[Double]](repeating: [Double](repeating: 0, count: classCount), count: n)
        var scored = [Bool](repeating: false, count: n)
        for (tree, inBag) in forest {
            for i in 0..<n where !inBag[i] {
                let p = tree.predictProbabilities(x[i])
                for c in 0..<classCount { votes[i][c] += p[c] }
                scored[i] = true
            }
        }
        var correct = 0, total = 0
        for i in 0..<n where scored[i] {
            total += 1
            if MLMath.argmax(votes[i]) == y[i] { correct += 1 }
        }

        self.classCount = classCount
        self.parameters = parameters
        self.trees = forest.map(\.tree)
        self.outOfBagAccuracy = total > 0 ? Double(correct) / Double(total) : nil
    }

    public func predictProbabilities(_ row: [Double]) -> [Double] {
        var sum = [Double](repeating: 0, count: classCount)
        for tree in trees {
            let p = tree.predictProbabilities(row)
            for c in 0..<classCount { sum[c] += p[c] }
        }
        return sum.map { $0 / Double(max(1, trees.count)) }
    }

    /// Mean decrease in Gini impurity, normalised to sum to 1.
    public var featureImportance: [Double] {
        guard let d = trees.first?.importance.count else { return [] }
        var total = [Double](repeating: 0, count: d)
        for tree in trees {
            let s = tree.importance.reduce(0, +)
            guard s > 0 else { continue }
            for j in 0..<d { total[j] += tree.importance[j] / s }
        }
        let s = total.reduce(0, +)
        return total.map { s > 0 ? $0 / s : 0 }
    }
}
