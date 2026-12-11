import Foundation
import CoreMotion

final class MotionSensor: @unchecked Sendable {
    static let hasHardware: Bool = CMMotionManager().isDeviceMotionAvailable
    let queue = DispatchQueue(label: "ergomotion.sensor", qos: .userInitiated)
    var onSample: ((MotionSample) -> Void)?
    var demo: UCIDemoStreams?
    var demoPosture: Posture = .sitting { didSet { position = 0 } }
    private let manager = CMMotionManager()
    private var timer: DispatchSourceTimer?
    private var position = 0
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
            timer.schedule(deadline: .now(), repeating: .milliseconds(20))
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

    private func replayNext() {
        guard let stream = demo?.streams[demoPosture.rawValue] else { return }
        onSample?(stream.sample(at: position))
        position += 1
    }
}
