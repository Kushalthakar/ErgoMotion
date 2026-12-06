import SwiftUI

/// Tab 3 — "How should the reminders behave?"
struct SettingsView: View {
    @Environment(PostureMonitor.self) private var monitor

    var body: some View {
        @Bindable var monitor = monitor
        NavigationStack {
            Form {
                Section {
                    Stepper("Sitting: remind after \(monitor.thresholdMinutes) min",
                            value: $monitor.thresholdMinutes, in: 1...120)
                    Stepper("Standing: remind after \(monitor.standingLimitMinutes) min",
                            value: $monitor.standingLimitMinutes, in: 1...120)
                    Stepper("Walking goal: \(monitor.walkingGoalMinutes) min",
                            value: $monitor.walkingGoalMinutes, in: 1...120)
                    Stepper("Streak ends after \(monitor.breakResetSeconds) s",
                            value: $monitor.breakResetSeconds, in: 15...300, step: 15)
                    Toggle("Notifications", isOn: $monitor.notificationsEnabled)
                } header: {
                    Text("Timers & reminders")
                } footer: {
                    Text("A streak ends after that many seconds of doing something else.")
                }
                Section {
                    Toggle("Use iPhone sensors", isOn: $monitor.useDevice)
                        .disabled(!MotionSensor.hasHardware || monitor.isRunning)
                    Toggle("Keep screen awake", isOn: $monitor.keepScreenAwake)
                } header: {
                    Text("Monitoring")
                } footer: {
                    Text("On: carry the phone in a front trouser pocket. Off: the app replays real UCI-HAR recordings (always in the Simulator). Keep the screen awake while monitoring, and stop monitoring to switch.")
                }
                Section("About the models") {
                    LabeledContent("Dataset", value: "UCI-HAR")
                    LabeledContent("Inference engine", value: monitor.engineName.isEmpty ? "—" : monitor.engineName)
                    LabeledContent("Window", value: "2.56 s at 50 Hz")
                    LabeledContent("Features per window", value: "\(FeatureExtractor.featureCount)")
                    LabeledContent("Postures", value: "Sitting · Standing · Active")
                    Label("Everything runs on this iPhone. No data leaves the device.", systemImage: "lock.shield")
                        .font(.footnote)
                }
            }
            .navigationTitle("Settings")
        }
    }
}
