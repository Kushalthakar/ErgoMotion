import SwiftUI
import UIKit
import Observation
import UserNotifications

enum Posture: String, CaseIterable, Identifiable {
    case sitting, standing, active
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    /// Name used for the timers ("Walking" reads better than "Active" there).
    var timerTitle: String { self == .active ? "Walking" : title }
    var symbol: String {
        switch self {
        case .sitting: "chair.fill"
        case .standing: "figure.stand"
        case .active: "figure.walk"
        }
    }
    var color: Color {
        switch self {
        case .sitting: .orange
        case .standing: .blue
        case .active: .green
        }
    }
}

/// Results the app measured itself while it was running (the "live session").
/// In demo mode the true posture is known (it is a labelled UCI-HAR recording),
/// so accuracy and a confusion matrix can be computed; with the iPhone's own
/// sensors there is no ground truth, so only the predictions are counted.
struct LiveStats {
    /// Order of `TrainingPipeline.classes`: active, sitting, standing.
    static let classes = TrainingPipeline.classes
    var windows = 0
    var labeled = 0
    var correct = 0
    var confusion = Array(repeating: Array(repeating: 0, count: LiveStats.classes.count), count: LiveStats.classes.count)
    var predicted: [String: Int] = [:]
    var confidenceSum = 0.0

    var accuracy: Double? { labeled > 0 ? Double(correct) / Double(labeled) : nil }
    var meanConfidence: Double { windows > 0 ? confidenceSum / Double(windows) : 0 }

    mutating func add(predicted label: String, truth: String?, confidence: Double) {
        windows += 1
        confidenceSum += confidence
        predicted[label, default: 0] += 1
        guard let truth, let t = Self.classes.firstIndex(of: truth),
              let p = Self.classes.firstIndex(of: label) else { return }
        labeled += 1
        confusion[t][p] += 1
        if t == p { correct += 1 }
    }
}

/// App state: loads the UCI-HAR models, runs sensor → classifier, smooths the
/// predictions, runs a timer for each posture, schedules reminders and records
/// the live session for the Models tab.
@MainActor @Observable
final class PostureMonitor {
    // Live state
    private(set) var isRunning = false
    private(set) var posture: Posture?
    private(set) var prediction: LivePrediction?
    /// Start of the current streak for each posture (nil = no streak).
    private(set) var streakStart: [Posture: Date] = [:]
    /// Time spent in each posture today.
    private(set) var today: [Posture: TimeInterval] = [:]
    /// Live-session results per model.
    private(set) var live: [ModelChoice: LiveStats] = [:]

    // Models (all produced by the trainer from UCI-HAR)
    private(set) var report: ModelMetricsReport?
    private(set) var available: [ModelChoice] = []
    private(set) var engineName = ""
    private(set) var demo: UCIDemoStreams?
    /// True while the models and report load in the background at launch.
    private(set) var isLoading = true
    var modelsReady: Bool { !available.isEmpty }

    // Settings
    var useDevice: Bool
    /// Sitting reminder (micro-break) after this many minutes.
    var thresholdMinutes = 30 { didSet { rescheduleReminder(for: .sitting) } }
    /// Standing reminder (change position) after this many minutes.
    var standingLimitMinutes = 30 { didSet { rescheduleReminder(for: .standing) } }
    /// Walking goal shown on the walking ring (a goal, not a warning).
    var walkingGoalMinutes = 10
    /// A streak ends after this long doing something else.
    var breakResetSeconds = 60
    var notificationsEnabled = true {
        didSet {
            if notificationsEnabled { Posture.allCases.forEach { rescheduleReminder(for: $0) } } else { cancelReminders() }
        }
    }
    var keepScreenAwake = false { didSet { updateIdleTimer() } }
    var model: ModelChoice = .randomForest { didSet { classifier.choice = model } }
    var demoPosture: Posture = .sitting {
        didSet {
            // Switch recordings on the sensor queue and start a fresh window, so the
            // prediction reflects the new recording instead of a mix of old and new.
            let posture = demoPosture
            recent.removeAll()
            sensor.queue.async { [sensor, classifier] in
                sensor.demoPosture = posture
                classifier.reset()
            }
        }
    }

    @ObservationIgnored private let sensor = MotionSensor()
    @ObservationIgnored private let classifier: LiveClassifier
    @ObservationIgnored private var recent: [Posture] = []
    /// When we last left each posture while its streak was still open.
    @ObservationIgnored private var leftAt: [Posture: Date] = [:]

    init() {
        let classifier = LiveClassifier()
        self.classifier = classifier
        useDevice = MotionSensor.hasHardware
        let sensor = self.sensor
        sensor.onSample = { [weak self, classifier, sensor] sample in
            guard var p = classifier.ingest(sample) else { return }
            // In demo mode the recording being replayed is the true posture.
            if sensor.isReplaying { p.truth = sensor.demoPosture.rawValue }
            let prediction = p
            Task { @MainActor in self?.handle(prediction) }
        }
        cancelReminders()   // monitoring is off at launch, so no reminder should be pending
        loadModels()
    }

    /// Loads what the trainer bundled — CoreML models, report, demo recordings — on a
    /// background thread, so the first screen appears immediately. The 1.9 MB Swift model
    /// file is only a fallback and is skipped when the CoreML models are present.
    private func loadModels() {
        Task.detached(priority: .userInitiated) { [weak self, classifier] in
            func resource(_ name: String) -> URL? { Bundle.main.url(forResource: name, withExtension: "json") }
            classifier.loadCoreMLModels()
            if !classifier.usesCoreML, let bundle = resource("ErgoModels").flatMap({ try? ModelBundle.load(from: $0) }) {
                classifier.install(bundle)
            }
            let report = resource("ModelMetrics").flatMap { try? ModelMetricsReport.load(from: $0) }
            let demo = resource("UCIDemoStreams").flatMap { try? UCIDemoStreams.load(from: $0) }
            await self?.finishLoading(report: report, demo: demo)
        }
    }

    private func finishLoading(report: ModelMetricsReport?, demo: UCIDemoStreams?) {
        self.report = report
        self.demo = demo
        sensor.queue.async { [sensor] in sensor.demo = demo }
        engineName = classifier.engineName
        available = classifier.available
        if let first = available.first, !available.contains(model) { model = first }
        classifier.choice = model
        isLoading = false
    }

    // MARK: Timers

    /// Length of the current streak for a posture.
    func streak(_ p: Posture) -> TimeInterval {
        streakStart[p].map { Date().timeIntervalSince($0) } ?? 0
    }

    /// Minutes the ring of a posture fills up to.
    func limitMinutes(_ p: Posture) -> Int {
        switch p {
        case .sitting: thresholdMinutes
        case .standing: standingLimitMinutes
        case .active: walkingGoalMinutes
        }
    }

    /// The sitting streak (used by existing views).
    var sittingElapsed: TimeInterval { streak(.sitting) }

    func resetLive() { live = [:] }

    // MARK: Monitoring

    func toggle() {
        isRunning.toggle()
        if isRunning {
            recent.removeAll()
            let pocket = useDevice && MotionSensor.hasHardware
            sensor.queue.async { [classifier] in
                classifier.reset()
                classifier.pocketMode = pocket
            }
            sensor.start(useDevice: useDevice)
        } else {
            sensor.stop()
            streakStart = [:]
            leftAt = [:]
            posture = nil
            prediction = nil
            cancelReminders()
        }
        updateIdleTimer()
    }

    private func handle(_ p: LivePrediction) {
        guard isRunning, let raw = Posture(rawValue: p.label) else { return }
        prediction = p
        live[p.model, default: LiveStats()].add(predicted: p.label, truth: p.truth, confidence: p.confidence)

        // Majority vote over the last 5 windows (~6 s) so the label doesn't flicker;
        // on a tie the most recent posture wins.
        recent = Array((recent + [raw]).suffix(5))
        let counts = Dictionary(recent.map { ($0, 1) }, uniquingKeysWith: +)
        let top = counts.values.max() ?? 0
        let smoothed = recent.last { counts[$0] == top } ?? raw
        posture = smoothed
        today[smoothed, default: 0] += Double(FeatureExtractor.hopSize) / FeatureExtractor.sampleRate
        updateStreaks(current: smoothed)
    }

    /// One rule for all three postures: a streak starts when you enter the posture and
    /// ends once you have been doing something else for `breakResetSeconds`
    /// (so a short pause doesn't end it).
    private func updateStreaks(current: Posture) {
        let now = Date()
        for p in Posture.allCases {
            if p == current {
                leftAt[p] = nil
                if streakStart[p] == nil {
                    streakStart[p] = now
                    rescheduleReminder(for: p)
                }
            } else if streakStart[p] != nil {
                let left = leftAt[p] ?? now
                leftAt[p] = left
                if now.timeIntervalSince(left) >= TimeInterval(breakResetSeconds) {
                    streakStart[p] = nil
                    leftAt[p] = nil
                    cancelReminders(for: p)
                }
            }
        }
    }

    private func updateIdleTimer() {
        UIApplication.shared.isIdleTimerDisabled = keepScreenAwake && isRunning
    }

    // MARK: Reminders (sitting and standing; walking has a goal, not a warning)

    private static let followUps = 8

    private func reminderIDs(_ p: Posture) -> [String] {
        ["\(p.rawValue).first"] + (1...Self.followUps).map { "\(p.rawValue).\($0)" }
    }

    /// (Re)schedules the reminder of a posture for its current streak: first when the
    /// limit is reached, then again every limit while the streak lasts.
    private func rescheduleReminder(for p: Posture) {
        cancelReminders(for: p)
        guard p != .active, notificationsEnabled, let start = streakStart[p] else { return }
        let limit = TimeInterval(limitMinutes(p) * 60)
        let firstIn = max(1, limit - Date().timeIntervalSince(start))
        let content = UNMutableNotificationContent()
        if p == .sitting {
            content.title = "Time for a micro-break"
            content.body = "You've been sitting for \(thresholdMinutes) min or more — stand up and stretch."
        } else {
            content.title = "Time to change position"
            content.body = "You've been standing for \(standingLimitMinutes) min or more — sit down or walk for a bit."
        }
        content.sound = .default
        let center = UNUserNotificationCenter.current()
        for (k, id) in reminderIDs(p).enumerated() {
            let trigger = UNTimeIntervalNotificationTrigger(timeInterval: firstIn + limit * Double(k), repeats: false)
            center.add(UNNotificationRequest(identifier: id, content: content, trigger: trigger))
        }
    }

    private func cancelReminders(for p: Posture) {
        UNUserNotificationCenter.current().removePendingNotificationRequests(withIdentifiers: reminderIDs(p))
    }

    private func cancelReminders() {
        for p in Posture.allCases { cancelReminders(for: p) }
    }
}
