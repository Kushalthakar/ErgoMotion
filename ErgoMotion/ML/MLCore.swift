//
//  MLCore.swift — shared building blocks for the from-scratch models.
//  Compiled into both the iOS app and the macOS trainer (no Apple-only APIs).
//

import Foundation

/// Any model that outputs a probability per class.
public protocol ProbabilisticClassifier {
    var classCount: Int { get }
    func predictProbabilities(_ row: [Double]) -> [Double]
}

public extension ProbabilisticClassifier {
    func predict(_ row: [Double]) -> Int { MLMath.argmax(predictProbabilities(row)) }
    func predict(_ rows: [[Double]]) -> [Int] { rows.map { predict($0) } }
}

/// Deterministic SplitMix64 generator, so every training run is reproducible.
public struct SeededGenerator: RandomNumberGenerator, Sendable {
    private var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

public enum MLMath {
    public static func argmax(_ v: [Double]) -> Int {
        var best = 0
        for i in v.indices where v[i] > v[best] { best = i }
        return best
    }

    /// Numerically stable softmax.
    public static func softmax(_ z: [Double]) -> [Double] {
        let m = z.max() ?? 0
        let e = z.map { exp($0 - m) }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }

    public static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var s = 0.0
        for i in 0..<min(a.count, b.count) { s += a[i] * b[i] }
        return s
    }
}

/// Z-score feature scaling (population standard deviation), fitted on training data only.
public struct Standardizer: Codable, Sendable {
    public var means: [Double]
    public var scales: [Double]

    public init(fitting x: [[Double]]) {
        let d = x.first?.count ?? 0
        let n = Double(max(1, x.count))
        var mean = [Double](repeating: 0, count: d)
        var sq = [Double](repeating: 0, count: d)
        for row in x { for j in 0..<d { mean[j] += row[j] } }
        for j in 0..<d { mean[j] /= n }
        for row in x { for j in 0..<d { let c = row[j] - mean[j]; sq[j] += c * c } }
        means = mean
        scales = sq.map { let s = ($0 / n).squareRoot(); return s > 1e-12 ? s : 1 }
    }

    public func transform(_ row: [Double]) -> [Double] {
        (0..<row.count).map { (row[$0] - means[$0]) / scales[$0] }
    }
}
