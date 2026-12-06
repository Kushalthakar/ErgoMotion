import SwiftUI

/// Tab 1 — "What am I doing right now, and do I need a break?"
/// Simple layout: one big ring, one button, two pickers, three timers.
struct MonitorView: View {
    @Environment(PostureMonitor.self) private var monitor

    var body: some View {
        NavigationStack {
            Group {
                if monitor.isLoading {
                    ProgressView("Loading models…")
                } else if monitor.modelsReady {
                    ScrollView {
                        VStack(spacing: 20) {
                            PostureHero()
                            ControlsCard()
                            TimersCard()
                        }
                        .padding()
                    }
                    .background(Color(.systemGroupedBackground))
                } else {
                    TrainFirstView()
                }
            }
            .navigationTitle("ErgoMotion")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

/// Shown until the trainer has produced the UCI-HAR models.
struct TrainFirstView: View {
    var body: some View {
        ContentUnavailableView {
            Label("Train the models first", systemImage: "brain")
        } description: {
            Text("""
            1. Download the UCI-HAR dataset.
            2. Open Package.swift in Xcode and run the ergo-trainer scheme.
            3. Re-open ErgoMotion.xcodeproj and run the app.
            """)
            .multilineTextAlignment(.leading)
        }
    }
}

private struct Card<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 12) { content }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
            .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 20))
    }
}

// MARK: - Big ring

/// The posture in the middle of a ring that fills with the model's confidence.
/// Tapping the ring starts or stops monitoring, the same as the button.
private struct PostureHero: View {
    @Environment(PostureMonitor.self) private var monitor

    private var tint: Color { monitor.posture?.color ?? .secondary }
    private var confidence: Double { monitor.isRunning ? (monitor.prediction?.confidence ?? 0) : 0 }

    private var headline: String {
        if let p = monitor.posture { return p.title }
        return monitor.isRunning ? "Listening…" : "Paused"
    }

    private var subtitle: String {
        guard monitor.isRunning else { return "Tap to start" }
        guard let pred = monitor.prediction else { return "First result in 2.56 s" }
        return "\(Int(pred.confidence * 100))% sure"
    }

    var body: some View {
        VStack(spacing: 18) {
            ZStack {
                Circle()
                    .stroke(Color(.systemGray5), lineWidth: 16)
                Circle()
                    .trim(from: 0, to: confidence)
                    .stroke(tint, style: StrokeStyle(lineWidth: 16, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                VStack(spacing: 6) {
                    Image(systemName: monitor.posture?.symbol ?? (monitor.isRunning ? "ellipsis" : "play.fill"))
                        .font(.system(size: 46, weight: .semibold))
                        .foregroundStyle(tint)
                        .contentTransition(.symbolEffect(.replace))
                    Text(headline)
                        .font(.title.bold())
                    Text(subtitle)
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: 230, height: 230)
            .contentShape(Circle())
            .onTapGesture { monitor.toggle() }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isButton)
            .accessibilityHint(monitor.isRunning ? "Stops monitoring" : "Starts monitoring")

            ProbabilityChips()

            Button {
                monitor.toggle()
            } label: {
                Label(monitor.isRunning ? "Stop" : "Start",
                      systemImage: monitor.isRunning ? "stop.fill" : "play.fill")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .tint(monitor.isRunning ? Color.red : Color.accentColor)
        }
        .padding(.vertical, 8)
        .animation(.snappy, value: monitor.posture)
        .animation(.easeOut(duration: 0.4), value: confidence)
        .sensoryFeedback(.selection, trigger: monitor.posture)
    }
}

/// One chip per posture with the model's probability. The winning chip is filled.
/// Tap a chip to see what the model looks at for that posture.
private struct ProbabilityChips: View {
    @Environment(PostureMonitor.self) private var monitor
    @State private var explained: Posture?

    private func hint(_ p: Posture) -> String {
        switch p {
        case .sitting: "Still, with the body tilted back: gravity points a little differently than when standing."
        case .standing: "Still and upright. The hardest one: it differs from sitting only by a small tilt."
        case .active: "Moving: the jerk (change in acceleration) features jump. The easiest posture to detect."
        }
    }

    var body: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                ForEach(Posture.allCases) { p in
                    let value = monitor.prediction?.probabilities[p.rawValue] ?? 0
                    let isTop = monitor.isRunning && monitor.posture == p
                    Button {
                        withAnimation(.snappy) { explained = explained == p ? nil : p }
                    } label: {
                        VStack(spacing: 2) {
                            Text("\(Int(value * 100))%")
                                .font(.headline.monospacedDigit())
                            Text(p.title)
                                .font(.caption)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .foregroundStyle(isTop ? Color.white : Color.primary)
                        .background(isTop ? p.color : Color(.secondarySystemGroupedBackground),
                                    in: RoundedRectangle(cornerRadius: 14))
                        .overlay(RoundedRectangle(cornerRadius: 14)
                            .stroke(explained == p ? p.color : Color.clear, lineWidth: 2))
                    }
                    .buttonStyle(.plain)
                }
            }
            if let p = explained {
                Text(hint(p))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .transition(.opacity)
            }
        }
    }
}

// MARK: - Model and recording

private struct ControlsCard: View {
    @Environment(PostureMonitor.self) private var monitor

    var body: some View {
        @Bindable var monitor = monitor
        Card {
            Text("Model").font(.subheadline.bold()).foregroundStyle(.secondary)
            Picker("Model", selection: $monitor.model) {
                ForEach(monitor.available) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)

            if !monitor.useDevice {
                Text("Recording").font(.subheadline.bold()).foregroundStyle(.secondary)
                if let demo = monitor.demo {
                    Picker("Recording", selection: $monitor.demoPosture) {
                        ForEach(Posture.allCases) { p in
                            Text(p.timerTitle).tag(p)
                        }
                    }
                    .pickerStyle(.segmented)
                    if let s = demo.streams[monitor.demoPosture.rawValue] {
                        Text("UCI-HAR test subject \(s.subject) · \(Int(s.seconds)) s loop")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                } else {
                    Text("No recordings bundled. Run the trainer, or turn on iPhone sensors in Settings.")
                        .font(.caption).foregroundStyle(.orange)
                }
            }
        }
    }
}

// MARK: - Timers

/// Three tiles side by side. The switch shows either the current streak or today's total.
private struct TimersCard: View {
    @Environment(PostureMonitor.self) private var monitor
    @State private var showToday = false

    var body: some View {
        Card {
            HStack {
                Text("Timers").font(.subheadline.bold()).foregroundStyle(.secondary)
                Spacer()
                Picker("Show", selection: $showToday) {
                    Text("Streak").tag(false)
                    Text("Today").tag(true)
                }
                .pickerStyle(.segmented)
                .frame(width: 160)
            }
            TimelineView(.periodic(from: .now, by: 1)) { _ in
                HStack(spacing: 8) {
                    ForEach(Posture.allCases) { p in
                        TimerTile(posture: p,
                                  shown: showToday ? (monitor.today[p] ?? 0) : monitor.streak(p),
                                  streak: monitor.streak(p),
                                  limitMinutes: monitor.limitMinutes(p),
                                  isCurrent: monitor.isRunning && monitor.posture == p)
                    }
                }
            }
            Text("Sitting and standing remind you at their limit; walking has a goal. A streak ends after \(monitor.breakResetSeconds) s of something else.")
                .font(.caption).foregroundStyle(.secondary)
        }
    }
}

private struct TimerTile: View {
    let posture: Posture
    let shown: TimeInterval
    let streak: TimeInterval
    let limitMinutes: Int
    let isCurrent: Bool

    private var progress: Double { min(streak / Double(max(1, limitMinutes) * 60), 1) }
    private var ringColor: Color {
        guard progress >= 1 else { return posture.color }
        return posture == .active ? .green : .red   // goal reached / limit passed
    }

    private func clock(_ t: TimeInterval) -> String {
        let s = Int(t)
        return s >= 3600 ? String(format: "%dh %02dm", s / 3600, s % 3600 / 60)
                         : String(format: "%d:%02d", s / 60, s % 60)
    }

    var body: some View {
        VStack(spacing: 6) {
            ZStack {
                Circle().stroke(Color(.systemGray5), lineWidth: 6)
                Circle().trim(from: 0, to: progress)
                    .stroke(ringColor, style: StrokeStyle(lineWidth: 6, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Image(systemName: posture.symbol)
                    .font(.system(size: 18))
                    .foregroundStyle(posture.color)
            }
            .frame(width: 52, height: 52)
            Text(posture.timerTitle).font(.caption.bold())
            Text(clock(shown))
                .font(.headline.monospacedDigit())
                .foregroundStyle(shown > 0 ? Color.primary : Color.secondary)
            Text(posture == .active ? "goal \(limitMinutes) min" : "limit \(limitMinutes) min")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 10)
        .background(isCurrent ? posture.color.opacity(0.12) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 14))
        .animation(.easeOut, value: isCurrent)
    }
}
