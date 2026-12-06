import Foundation
import CoreMotion

/// 50 Hz motion samples in the UCI-HAR convention, from either
///  • the iPhone's sensors (CoreMotion), or
///  • a replay of real UCI-HAR test-subject recordings (demo mode / Simulator).
/// Thread-safe by design: samples, replay position and demo state live on `queue`.
final class MotionSensor: @unchecked Sendable {
    /// Checked once: false in the iOS Simulator, true on an iPhone.
    static let hasHardware: Bool = CMMotionManager().isDeviceMotionAvailable

    let queue = DispatchQueue(label: "ergomotion.sensor", qos: .userInitiated)
    var onSample: ((MotionSample) -> Void)?
    /// Recordings to replay in demo mode.
    var demo: UCIDemoStreams?
    /// Which recording to replay ("sitting", "standing" or "active"); switching restarts it.
    /// Set it on `queue` (PostureMonitor does).
    var demoPosture: Posture = .sitting { didSet { position = 0 } }
    private let manager = CMMotionManager()
    private var timer: DispatchSourceTimer?
    private var position = 0
    /// True while replaying a UCI-HAR recording (its label is then the true posture).
    private(set) var isReplaying = false

    func start(useDevice: Bool) {
        stop()
        isReplaying = !(useDevice && manager.isDeviceMotionAvailable)
        if useDevice, manager.isDeviceMotionAvailable {
            let op = OperationQueue()
            op.underlyingQueue = queue
            manager.deviceMotionUpdateInterval = 1 / FeatureExtractor.sampleRate
            manager.startDeviceMotionUpdates(to: op) { [weak self] m, _ in
                guard let m else { return }
                self?.onSample?(AxisMapping.uciSample(
                    user: SIMD3(m.userAcceleration.x, m.userAcceleration.y, m.userAcceleration.z),
                    gravity: SIMD3(m.gravity.x, m.gravity.y, m.gravity.z),
                    rotation: SIMD3(m.rotationRate.x, m.rotationRate.y, m.rotationRate.z)))
            }
        } else {
            position = 0
            let timer = DispatchSource.makeTimerSource(queue: queue)
            timer.schedule(deadline: .now(), repeating: .milliseconds(20))   // 50 Hz
            timer.setEventHandler { [weak self] in self?.replayNext() }
            timer.resume()
            self.timer = timer
        }
    }

    func stop() {
        manager.stopDeviceMotionUpdates()
        timer?.cancel()
        timer = nil
    }

    /// UCI-HAR recordings are already in the dataset's axis convention: no mapping needed.
    private func replayNext() {
        guard let stream = demo?.streams[demoPosture.rawValue] else { return }
        onSample?(stream.sample(at: position))
        position += 1
    }
}
