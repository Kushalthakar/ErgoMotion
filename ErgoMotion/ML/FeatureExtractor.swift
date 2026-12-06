//
//  FeatureExtractor.swift
//  ErgoMotion — shared between the iOS app and the macOS CreateML trainer.
//
//  The SAME code turns a 128-sample (2.56 s @ 50 Hz) inertial window into a
//  fixed feature vector, both when training on UCI-HAR and when running
//  live inference on the iPhone. Keeping one implementation guarantees that
//  the model sees identical features in training and in production.
//

import Foundation

/// One inertial sample expressed in the UCI-HAR sensor convention:
/// accelerations in standard gravity units (g, Android sign convention,
/// i.e. +1 g on the up-pointing axis at rest), angular velocity in rad/s.
public struct MotionSample: Sendable, Equatable {
    /// Total acceleration = gravity + body (user) acceleration, in g.
    public var totalAcc: SIMD3<Double>
    /// Body acceleration with gravity removed, in g.
    public var bodyAcc: SIMD3<Double>
    /// Angular velocity, rad/s.
    public var gyro: SIMD3<Double>

    public init(totalAcc: SIMD3<Double>, bodyAcc: SIMD3<Double>, gyro: SIMD3<Double>) {
        self.totalAcc = totalAcc
        self.bodyAcc = bodyAcc
        self.gyro = gyro
    }

    /// Gravity component (total − body).
    public var gravity: SIMD3<Double> { totalAcc - bodyAcc }
}

/// iPhone CoreMotion → UCI-HAR convention: negate accelerations (Android sign),
/// swap x/y (UCI x = body vertical for a pocket phone) and flip z to stay right-handed.
public enum AxisMapping {
    public static func uciSample(user: SIMD3<Double>, gravity: SIMD3<Double>, rotation r: SIMD3<Double>) -> MotionSample {
        func map(_ a: SIMD3<Double>) -> SIMD3<Double> { SIMD3(-a.y, -a.x, a.z) }
        return MotionSample(totalAcc: map(user + gravity), bodyAcc: map(user), gyro: SIMD3(r.y, r.x, -r.z))
    }
}

public enum FeatureExtractor {
    /// Samples per window (2.56 s at 50 Hz, same as UCI-HAR).
    public static let windowSize = 128
    /// Hop between windows (50 % overlap, same as UCI-HAR).
    public static let hopSize = 64
    /// Sampling rate in Hz.
    public static let sampleRate = 50.0

    private static let statSuffixes = ["mean", "std", "min", "max", "iqr", "energy"]
    private static let magnitudeSignals = ["bodyAccMag", "gyroMag", "bodyAccJerkMag", "gyroJerkMag"]
    private static let axes = ["x", "y", "z"]

    /// Ordered feature names. These become the CreateML feature columns and
    /// therefore the CoreML model's input names.
    public static let featureNames: [String] = {
        var names: [String] = []
        for signal in magnitudeSignals {
            for stat in statSuffixes { names.append("\(signal)_\(stat)") }
        }
        for a in axes { names.append("bodyAcc_\(a)_std"); names.append("bodyAcc_\(a)_mad") }
        for a in axes { names.append("gyro_\(a)_std"); names.append("gyro_\(a)_mad") }
        for a in axes { names.append("gravity_\(a)_mean") }
        names.append("gravity_tiltAngle")
        names += ["bodyAcc_corr_xy", "bodyAcc_corr_xz", "bodyAcc_corr_yz"]
        names += ["bodyAccMag_dominantFreq", "bodyAccMag_gaitBandRatio"]
        return names
    }()

    public static var featureCount: Int { featureNames.count }

    /// Computes the feature vector (ordered as `featureNames`) for one window.
    public static func features(from window: [MotionSample]) -> [Double] {
        guard !window.isEmpty else { return Array(repeating: 0, count: featureCount) }

        let bodyMag = window.map { norm($0.bodyAcc) }
        let gyroMag = window.map { norm($0.gyro) }
        let bodyJerkMag = jerkMagnitude(window.map(\.bodyAcc))
        let gyroJerkMag = jerkMagnitude(window.map(\.gyro))

        var f: [Double] = []
        f.reserveCapacity(featureCount)

        // 4 magnitude signals × 6 statistics = 24
        for signal in [bodyMag, gyroMag, bodyJerkMag, gyroJerkMag] {
            f += fullStats(signal)
        }

        // Per-axis variability (body acc + gyro) = 12
        for i in 0..<3 {
            let c = window.map { $0.bodyAcc[i] }
            f.append(std(c)); f.append(mad(c))
        }
        for i in 0..<3 {
            let c = window.map { $0.gyro[i] }
            f.append(std(c)); f.append(mad(c))
        }

        // Posture / orientation from gravity = 4
        let g = window.map(\.gravity)
        let gMean = SIMD3(mean(g.map(\.x)), mean(g.map(\.y)), mean(g.map(\.z)))
        f += [gMean.x, gMean.y, gMean.z]
        let gLen = norm(gMean)
        // Angle between gravity and the device's (UCI) vertical x-axis.
        f.append(gLen > 1e-9 ? acos(max(-1, min(1, gMean.x / gLen))) : 0)

        // Axis correlations of body acceleration = 3
        let bx = window.map { $0.bodyAcc.x }
        let by = window.map { $0.bodyAcc.y }
        let bz = window.map { $0.bodyAcc.z }
        f += [corr(bx, by), corr(bx, bz), corr(by, bz)]

        // Frequency domain of body-acc magnitude = 2
        let (dominant, gaitRatio) = spectral(bodyMag)
        f += [dominant, gaitRatio]

        return f
    }

    /// Same as `features(from:)` but keyed by feature name (CoreML input format).
    public static func featureDictionary(from window: [MotionSample]) -> [String: Double] {
        Dictionary(uniqueKeysWithValues: zip(featureNames, features(from: window)))
    }

    // MARK: - Math helpers

    static func norm(_ v: SIMD3<Double>) -> Double { (v * v).sum().squareRoot() }

    static func mean(_ x: [Double]) -> Double {
        x.isEmpty ? 0 : x.reduce(0, +) / Double(x.count)
    }

    static func std(_ x: [Double]) -> Double {
        guard x.count > 1 else { return 0 }
        let m = mean(x)
        return (x.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(x.count - 1)).squareRoot()
    }

    static func mad(_ x: [Double]) -> Double {
        let m = mean(x)
        return mean(x.map { abs($0 - m) })
    }

    static func percentile(_ sorted: [Double], _ p: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        let pos = p * Double(sorted.count - 1)
        let lo = Int(pos.rounded(.down))
        let hi = min(lo + 1, sorted.count - 1)
        let frac = pos - Double(lo)
        return sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }

    /// mean, std, min, max, iqr, energy
    static func fullStats(_ x: [Double]) -> [Double] {
        let sorted = x.sorted()
        let energy = mean(x.map { $0 * $0 })
        return [
            mean(x),
            std(x),
            sorted.first ?? 0,
            sorted.last ?? 0,
            percentile(sorted, 0.75) - percentile(sorted, 0.25),
            energy
        ]
    }

    static func corr(_ a: [Double], _ b: [Double]) -> Double {
        let n = min(a.count, b.count)
        guard n > 1 else { return 0 }
        let ma = mean(a), mb = mean(b)
        var cov = 0.0, va = 0.0, vb = 0.0
        for i in 0..<n {
            let da = a[i] - ma, db = b[i] - mb
            cov += da * db; va += da * da; vb += db * db
        }
        let denom = (va * vb).squareRoot()
        return denom > 1e-12 ? cov / denom : 0
    }

    static func jerkMagnitude(_ v: [SIMD3<Double>]) -> [Double] {
        guard v.count > 1 else { return [0] }
        return (1..<v.count).map { norm((v[$0] - v[$0 - 1]) * sampleRate) }
    }

    private static let twiddles = makeTwiddles(windowSize)

    private static func makeTwiddles(_ n: Int) -> (cos: [[Double]], sin: [[Double]]) {
        let rows = (0..<(n / 2)).map { k in (0..<n).map { -2 * Double.pi * Double(k * $0) / Double(n) } }
        return (rows.map { row in row.map { cos($0) } }, rows.map { row in row.map { sin($0) } })
    }

    /// Returns (dominant frequency in Hz, fraction of spectral power in the 0.5–3 Hz gait band).
    static func spectral(_ x: [Double]) -> (Double, Double) {
        let n = x.count
        guard n >= 8 else { return (0, 0) }
        let m = mean(x)
        let centered = x.map { $0 - m }
        var bestPower = 0.0, bestFreq = 0.0, total = 0.0, band = 0.0
        let table = n == windowSize ? twiddles : makeTwiddles(n)
        for k in 1..<(n / 2) {
            var re = 0.0, im = 0.0
            for t in 0..<n {
                re += centered[t] * table.cos[k][t]
                im += centered[t] * table.sin[k][t]
            }
            let power = re * re + im * im
            let freq = Double(k) * sampleRate / Double(n)
            total += power
            if freq >= 0.5 && freq <= 3.0 { band += power }
            if power > bestPower { bestPower = power; bestFreq = freq }
        }
        return (bestFreq, total > 1e-12 ? band / total : 0)
    }
}
