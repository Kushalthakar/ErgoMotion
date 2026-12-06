import SwiftUI
import Charts

/// Tab 2 — "How good is the machine learning, and is the Random Forest better?"
/// Three short pages instead of one long list:
///   Results — one model's score on the UCI-HAR test people
///   Live    — what the app measured in this session
///   Compare — all models side by side, the significance test and feature importance
struct ModelsView: View {
    @Environment(PostureMonitor.self) private var monitor

    var body: some View {
        NavigationStack {
            Group {
                if monitor.isLoading {
                    ProgressView("Loading models…")
                } else if let report = monitor.report, !report.models.isEmpty {
                    ReportView(report: report)
                } else {
                    TrainFirstView()
                }
            }
            .navigationTitle("Models")
            .navigationBarTitleDisplayMode(.inline)
        }
    }
}

private enum ModelsPage: String, CaseIterable, Identifiable {
    case results = "Results", live = "Live", compare = "Compare"
    var id: Self { self }
}

private struct ReportView: View {
    let report: ModelMetricsReport
    @State private var page: ModelsPage = .results

    var body: some View {
        List {
            Section {
                Picker("Page", selection: $page) {
                    ForEach(ModelsPage.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .listRowBackground(Color.clear)
                .listRowInsets(EdgeInsets())
            }
            switch page {
            case .results: ResultsPage(report: report)
            case .live: LiveSection(report: report)
            case .compare: ComparePage(report: report)
            }
        }
        .listSectionSpacing(16)
        .animation(.snappy, value: page)
    }
}

// MARK: - Results page

private struct ResultsPage: View {
    let report: ModelMetricsReport
    @State private var selectedID: String

    init(report: ModelMetricsReport) {
        self.report = report
        _selectedID = State(initialValue: report.models.first?.id ?? "")
    }

    private var model: ModelEvaluation {
        report.models.first(where: { $0.id == selectedID }) ?? report.models[0]
    }

    var body: some View {
        Group {
            Section {
                Picker("Model", selection: $selectedID) {
                    ForEach(report.models) { m in Text(m.name).tag(m.id) }
                }
                .pickerStyle(.menu)
                AccuracySummary(model: model)
            } footer: {
                Text("Tested on \(report.testSamples) windows from 9 people the models never saw (trained on \(report.trainSamples) windows from 21 people).")
            }
            ScoresSection(model: model)
            ConfusionSection(classes: report.classes, matrix: model.confusion)
        }
    }
}

private struct AccuracySummary: View {
    let model: ModelEvaluation
    private var passes: Bool { model.accuracy >= 0.8 }

    var body: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 2) {
                Text(String(format: "%.1f%%", model.accuracy * 100))
                    .font(.system(size: 48, weight: .bold, design: .rounded))
                    .contentTransition(.numericText())
                Text(String(format: "accuracy · macro F1 %.2f", model.macroF1))
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer()
            Label(passes ? "Beats 80 %" : "Below 80 %",
                  systemImage: passes ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.subheadline.bold())
                .padding(.horizontal, 10).padding(.vertical, 6)
                .foregroundStyle(passes ? Color.green : Color.red)
                .background((passes ? Color.green : Color.red).opacity(0.12), in: Capsule())
        }
        .animation(.snappy, value: model.id)
    }
}

// MARK: - Live page

/// What the app measured itself while you used it. This changes as you use the app.
private struct LiveSection: View {
    @Environment(PostureMonitor.self) private var monitor
    let report: ModelMetricsReport
    @State private var choice: ModelChoice = .randomForest

    private var stats: LiveStats? { monitor.live[choice] }

    /// The matching UCI-HAR test accuracy, for comparison.
    private var uciAccuracy: Double? {
        let prefix = monitor.engineName == "CoreML" ? "coreml-" : ""
        let id = prefix + (choice == .randomForest ? "rf" : "lr")
        return report.models.first(where: { $0.id == id })?.accuracy
    }

    private func percent(_ x: Double) -> String { String(format: "%.1f%%", x * 100) }

    var body: some View {
        ExplainedSection(title: "Your session",
                         meaning: "Every 2.56 s window the app classified since launch. In demo mode the replayed UCI-HAR recording is the true posture, so live accuracy and a confusion matrix are measured. With the iPhone's own sensors there is no ground truth, so only the predictions are counted.") {
            Picker("Model", selection: $choice) {
                ForEach(monitor.available) { m in Text(m.title).tag(m) }
            }
            .pickerStyle(.segmented)
            if let stats, stats.windows > 0 {
                HStack {
                    StatTile(value: "\(stats.windows)", label: "windows")
                    StatTile(value: stats.accuracy.map(percent) ?? "—", label: "live accuracy")
                    StatTile(value: percent(stats.meanConfidence), label: "confidence")
                }
                if stats.accuracy != nil {
                    ConfusionGrid(classes: LiveStats.classes, matrix: stats.confusion)
                    if let uci = uciAccuracy {
                        Text("UCI-HAR test accuracy for this model: \(percent(uci))")
                            .font(.footnote).foregroundStyle(.secondary)
                    }
                } else {
                    Text("iPhone sensors: no ground truth, so only the predictions are counted.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Button("Clear session data", role: .destructive) { monitor.resetLive() }
            } else {
                Label("Start monitoring on the Monitor tab. This session's results appear here.",
                      systemImage: "play.circle")
                    .font(.callout).foregroundStyle(.secondary)
            }
        }
        .onAppear {
            if !monitor.available.contains(choice), let first = monitor.available.first { choice = first }
        }
    }
}

private struct StatTile: View {
    let value: String
    let label: String
    var body: some View {
        VStack(spacing: 2) {
            Text(value).font(.title3.bold().monospacedDigit())
            Text(label).font(.caption2).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 6)
    }
}

// MARK: - Compare page

private struct ComparePage: View {
    let report: ModelMetricsReport

    private var significanceTests: [McNemarResult] {
        [report.coreMLMcnemar, report.mcnemar].compactMap { $0 }
    }

    var body: some View {
        Group {
            ComparisonSection(models: report.models)
            ForEach(significanceTests, id: \.reference) { test in
                SignificanceSection(test: test)
            }
            if !report.featureImportance.isEmpty {
                ImportanceSection(features: Array(report.featureImportance.prefix(6)))
            }
        }
    }
}

/// A section whose explanation hides behind a small (i) button in its header.
private struct ExplainedSection<Content: View>: View {
    let title: String
    let meaning: String
    @ViewBuilder var content: Content
    @State private var showInfo = false

    var body: some View {
        Section {
            if showInfo {
                Text(meaning).font(.callout).foregroundStyle(.secondary)
            }
            content
        } header: {
            HStack {
                Text(title)
                Spacer()
                Button {
                    withAnimation(.snappy) { showInfo.toggle() }
                } label: {
                    Image(systemName: showInfo ? "info.circle.fill" : "info.circle")
                        .font(.body)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("What does this mean?")
            }
        }
    }
}

/// Tap a bar to highlight that model and read its exact accuracy.
private struct ComparisonSection: View {
    let models: [ModelEvaluation]
    @State private var selectedID: String?

    var body: some View {
        ExplainedSection(title: "All models vs the 80 % target",
                         meaning: "Each bar is one model's accuracy on people it never saw. Blue models run in the app through CoreML; teal ones are the from-scratch Swift versions. The red line is the proposal's 80 % goal. Tap a bar to highlight it.") {
            Chart {
                ForEach(models) { m in
                    BarMark(x: .value("Accuracy", m.accuracy), y: .value("Model", m.name))
                        .foregroundStyle(m.id.hasPrefix("coreml") ? Color.blue : Color.teal)
                        .opacity(selectedID == nil || selectedID == m.id ? 1.0 : 0.35)
                        .annotation(position: .trailing) {
                            Text(String(format: "%.1f%%", m.accuracy * 100)).font(.caption)
                        }
                }
                RuleMark(x: .value("Target", 0.8))
                    .foregroundStyle(Color.red)
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [4]))
            }
            .chartXScale(domain: 0.0...1.18)      // room for the % labels after the bars
            .chartXAxis {
                AxisMarks(values: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) { value in
                    AxisGridLine()
                    AxisValueLabel(anchor: .top) {
                        if let v = value.as(Double.self) { Text("\(Int(v * 100))%") }
                    }
                }
            }
            .chartOverlay { proxy in
                GeometryReader { geo in
                    Rectangle().fill(.clear).contentShape(Rectangle())
                        .onTapGesture { location in
                            guard let plot = proxy.plotFrame else { return }
                            let y = location.y - geo[plot].origin.y
                            if let name: String = proxy.value(atY: y),
                               let tapped = models.first(where: { $0.name == name }) {
                                withAnimation(.snappy) {
                                    selectedID = selectedID == tapped.id ? nil : tapped.id
                                }
                            }
                        }
                }
            }
            .frame(height: CGFloat(50 + 40 * models.count))
        }
    }
}

private struct ConfusionSection: View {
    let classes: [String]
    let matrix: [[Int]]

    var body: some View {
        ExplainedSection(title: "Confusion matrix",
                         meaning: "Rows are the true posture, columns what the model predicted. The diagonal counts correct answers; anything off the diagonal is a mix-up. Sitting vs standing is the hardest pair.") {
            ConfusionGrid(classes: classes, matrix: matrix)
        }
    }
}

private struct ConfusionGrid: View {
    let classes: [String]
    let matrix: [[Int]]

    private var maxCount: Int { max(1, matrix.flatMap { $0 }.max() ?? 1) }

    var body: some View {
        Grid(horizontalSpacing: 4, verticalSpacing: 4) {
            GridRow {
                Text("true ↓ / said →").font(.caption2).foregroundStyle(.secondary)
                ForEach(classes, id: \.self) { name in
                    Text(name.capitalized).font(.caption.bold())
                }
            }
            ForEach(classes.indices, id: \.self) { i in
                GridRow {
                    Text(classes[i].capitalized).font(.caption.bold())
                    ForEach(classes.indices, id: \.self) { j in
                        cell(count: matrix[i][j], correct: i == j)
                    }
                }
            }
        }
    }

    private func cell(count: Int, correct: Bool) -> some View {
        let share = Double(count) / Double(maxCount)
        return Text("\(count)")
            .font(.subheadline.monospacedDigit().bold())
            .frame(maxWidth: .infinity, minHeight: 40)
            .foregroundStyle(share > 0.5 ? Color.white : Color.primary)
            .background((correct ? Color.green : Color.red).opacity(count == 0 ? 0.06 : 0.15 + 0.75 * share),
                        in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct ScoresSection: View {
    let model: ModelEvaluation

    var body: some View {
        ExplainedSection(title: "Score per posture",
                         meaning: "Precision: when the model says this posture, how often it is right. Recall: how many of the real cases it finds. F1 combines both (1.0 is perfect).") {
            ForEach(model.perClass, id: \.label) { c in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(c.label.capitalized).font(.subheadline.bold())
                        Spacer()
                        Text(String(format: "F1 %.2f", c.f1)).font(.subheadline.monospacedDigit().bold())
                    }
                    ProgressView(value: c.f1)
                        .tint(c.f1 >= 0.95 ? Color.green : (c.f1 >= 0.9 ? Color.blue : Color.orange))
                    Text(String(format: "precision %.2f · recall %.2f", c.precision, c.recall))
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                .padding(.vertical, 2)
            }
        }
    }
}

private struct ImportanceSection: View {
    let features: [FeatureScore]

    var body: some View {
        ExplainedSection(title: "What the Random Forest looks at",
                         meaning: "Gini importance: how much each feature helps the trees split the data. gravity_y_mean is body tilt; the jerk features measure how much you move.") {
            Chart(features) { f in
                BarMark(x: .value("Importance", f.importance), y: .value("Feature", f.name))
                    .foregroundStyle(Color.teal)
            }
            .chartXAxis(.hidden)
            .frame(height: 200)
        }
    }
}

private struct SignificanceSection: View {
    let test: McNemarResult
    private var significant: Bool { test.pValue < 0.05 }

    var body: some View {
        ExplainedSection(title: "\(test.reference) vs \(test.challenger)",
                         meaning: "McNemar's test compares the two models on the same test windows. Left: only the first model was right. Right: only the second was right. p < 0.05 means the difference is unlikely to be chance.") {
            HStack {
                StatTile(value: "\(test.b)", label: "only \(test.reference) right")
                StatTile(value: "\(test.c)", label: "only \(test.challenger) right")
                StatTile(value: String(format: "%.1e", test.pValue), label: "p-value")
            }
            Label(significant ? "Significant difference" : "No significant difference",
                  systemImage: significant ? "checkmark.seal.fill" : "equal.circle")
                .foregroundStyle(significant ? Color.green : Color.orange)
        }
    }
}
