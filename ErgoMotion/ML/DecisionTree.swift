//
//  DecisionTree.swift — CART classification tree grown by Gini impurity reduction.
//
//  Gini(S) = 1 − Σ_k p_k²
//  At each node we search (a random subset of) features and every midpoint
//  between consecutive distinct sorted values, and keep the split that
//  maximises  ΔGini = Gini(parent) − (n_L/n)·Gini(L) − (n_R/n)·Gini(R).
//

import Foundation

public struct DecisionTree: Codable, Sendable, ProbabilisticClassifier {
    public struct Node: Codable, Sendable {
        /// Split feature index, or −1 for a leaf.
        public var feature: Int
        public var threshold: Double
        public var left: Int
        public var right: Int
        /// Class distribution of the training samples (leaves only).
        public var probabilities: [Double]
    }

    public struct Parameters: Codable, Sendable {
        public var maxDepth: Int
        public var minSamplesSplit: Int
        public var minSamplesLeaf: Int
        /// Features examined per split (nil = all). Random forests use √d.
        public var maxFeatures: Int?

        public init(maxDepth: Int = 12, minSamplesSplit: Int = 4, minSamplesLeaf: Int = 2, maxFeatures: Int? = nil) {
            self.maxDepth = maxDepth; self.minSamplesSplit = minSamplesSplit
            self.minSamplesLeaf = minSamplesLeaf; self.maxFeatures = maxFeatures
        }
    }

    public let classCount: Int
    public private(set) var nodes: [Node] = []
    /// Unnormalised Gini importance: Σ n_node · ΔGini for splits on each feature.
    public private(set) var importance: [Double]

    public init<R: RandomNumberGenerator>(x: [[Double]], y: [Int], indices: [Int],
                                          classCount: Int, parameters: Parameters, rng: inout R) {
        self.classCount = classCount
        self.importance = [Double](repeating: 0, count: x.first?.count ?? 0)
        _ = grow(indices, depth: 0, x: x, y: y, p: parameters, rng: &rng)
    }

    public static func gini(_ counts: [Int], _ n: Int) -> Double {
        guard n > 0 else { return 0 }
        let inv = 1 / Double(n)
        var s = 0.0
        for c in counts { let p = Double(c) * inv; s += p * p }
        return 1 - s
    }

    public func predictProbabilities(_ row: [Double]) -> [Double] {
        var i = 0
        while nodes[i].feature >= 0 {
            i = row[nodes[i].feature] <= nodes[i].threshold ? nodes[i].left : nodes[i].right
        }
        return nodes[i].probabilities
    }

    public var depth: Int {
        func d(_ i: Int) -> Int { nodes[i].feature < 0 ? 0 : 1 + max(d(nodes[i].left), d(nodes[i].right)) }
        return nodes.isEmpty ? 0 : d(0)
    }

    // MARK: Growing

    private mutating func grow<R: RandomNumberGenerator>(_ idx: [Int], depth: Int, x: [[Double]], y: [Int],
                                                         p: Parameters, rng: inout R) -> Int {
        var counts = [Int](repeating: 0, count: classCount)
        for i in idx { counts[y[i]] += 1 }
        let n = idx.count
        let me = nodes.count
        nodes.append(Node(feature: -1, threshold: 0, left: -1, right: -1,
                          probabilities: counts.map { Double($0) / Double(max(1, n)) }))

        let parentGini = Self.gini(counts, n)
        if depth >= p.maxDepth || n < p.minSamplesSplit || parentGini <= 1e-12 { return me }

        // Random feature subset (the "random" in random forest).
        var features = Array(0..<(x.first?.count ?? 0))
        features.shuffle(using: &rng)
        features = Array(features.prefix(p.maxFeatures ?? features.count))

        var bestGain = 1e-12, bestFeature = -1, bestThreshold = 0.0
        for f in features {
            let sorted = idx.sorted { x[$0][f] < x[$1][f] }
            var left = [Int](repeating: 0, count: classCount)
            var right = counts
            for k in 0..<(n - 1) {
                let c = y[sorted[k]]
                left[c] += 1; right[c] -= 1
                let nl = k + 1, nr = n - nl
                let v = x[sorted[k]][f], next = x[sorted[k + 1]][f]
                guard v < next, nl >= p.minSamplesLeaf, nr >= p.minSamplesLeaf else { continue }
                let weighted = (Double(nl) * Self.gini(left, nl) + Double(nr) * Self.gini(right, nr)) / Double(n)
                let gain = parentGini - weighted
                if gain > bestGain { bestGain = gain; bestFeature = f; bestThreshold = (v + next) / 2 }
            }
        }
        guard bestFeature >= 0 else { return me }

        importance[bestFeature] += bestGain * Double(n)
        let leftIdx = idx.filter { x[$0][bestFeature] <= bestThreshold }
        let rightIdx = idx.filter { x[$0][bestFeature] > bestThreshold }
        let l = grow(leftIdx, depth: depth + 1, x: x, y: y, p: p, rng: &rng)
        let r = grow(rightIdx, depth: depth + 1, x: x, y: y, p: p, rng: &rng)
        nodes[me] = Node(feature: bestFeature, threshold: bestThreshold, left: l, right: r, probabilities: [])
        return me
    }
}
