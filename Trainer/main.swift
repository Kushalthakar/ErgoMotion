//
//  ErgoTrainer — trains & evaluates ErgoMotion's models on UCI-HAR, on a Mac.
//
//  Run from Xcode: File ▸ Open… ▸ Package.swift, choose the "ergo-trainer" scheme
//  and "My Mac", then Product ▸ Scheme ▸ Edit Scheme ▸ Run ▸ Arguments:
//    --data "/path/UCI HAR Dataset" --project "/path/ErgoMotion"
//
//  Pipeline
//   1. Load raw UCI-HAR inertial windows (train: 21 subjects, test: 9 unseen subjects).
//   2. Extract the 45 features with the app's FeatureExtractor (identical code on-device).
//   3. Map 6 UCI activities → {active, sitting, standing}.
//   4. TrainingPipeline: from-scratch Swift Random Forest (Gini) + softmax Logistic
//      Regression — 5-fold CV, final fit, held-out evaluation, OOB, Gini importance.
//   5. CreateML: train a Random Forest and a Logistic Regression, export them as
//      CoreML models (ErgoMotionRF.mlmodel, ErgoMotionLR.mlmodel). The app runs these
//      on-device through CoreML. Both are evaluated after compiling with CoreML.
//   6. Write ErgoModels.json, ModelMetrics.json, UCIDemoStreams.json (real test-subject
//      recordings the app replays in demo mode) and Reports/performance_report.md.
//

import Foundation
import ErgoFeatures
#if canImport(CreateML)
import CreateML
import CoreML
#endif

// MARK: - Options

struct Options {
    var dataDir: URL?
    var root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    var trees = 100
    var depth = 12
    var folds = 5
}

func parseOptions() -> Options {
    var o = Options()
    var args = Array(CommandLine.arguments.dropFirst())
    func path(_ s: String) -> URL { URL(fileURLWithPath: (s as NSString).expandingTildeInPath) }
    while !args.isEmpty {
        let a = args.removeFirst()
        let v: () -> String = { args.isEmpty ? "" : args.removeFirst() }
        switch a {
        case "--data": o.dataDir = path(v())
        case "--project": o.root = path(v())
        case "--trees": o.trees = Int(v()) ?? o.trees
        case "--depth": o.depth = Int(v()) ?? o.depth
        case "--folds": o.folds = Int(v()) ?? o.folds
        default:
            print("""
            Usage: ergo-trainer --data <UCI HAR Dataset> [--trees 100] [--depth 12] [--folds 5]
            """)
            exit(a == "--help" ? 0 : 1)
        }
    }
    if o.dataDir == nil { print("Missing --data <UCI HAR Dataset folder>"); exit(1) }
    return o
}

// MARK: - Data

let classes = TrainingPipeline.classes

/// UCI: 1 WALKING, 2 UPSTAIRS, 3 DOWNSTAIRS, 4 SITTING, 5 STANDING, 6 LAYING (→ sedentary).
func ergoClass(_ uci: Int) -> Int {
    switch uci {
    case 1, 2, 3: return 0
    case 5: return 2
    default: return 1
    }
}

func matrix(_ url: URL) throws -> [[Double]] {
    try String(contentsOf: url, encoding: .utf8).split(whereSeparator: \.isNewline).map {
        $0.split(separator: " ").compactMap { Double($0) }
    }
}

/// One UCI-HAR split: features + labels, plus (optionally) the raw windows,
/// original activity ids and subject ids (used to export the demo recordings).
struct UCISplit {
    var data = LabeledData()
    var windows: [[MotionSample]] = []
    var activities: [Int] = []
    var subjects: [Int] = []
}

func loadUCI(_ split: String, dir: URL, keepWindows: Bool = false) throws -> UCISplit {
    let base = dir.appendingPathComponent(split)
    let sig = { (name: String) in try matrix(base.appendingPathComponent("Inertial Signals/\(name)_\(split).txt")) }
    let t = try ["x", "y", "z"].map { try sig("total_acc_\($0)") }
    let b = try ["x", "y", "z"].map { try sig("body_acc_\($0)") }
    let g = try ["x", "y", "z"].map { try sig("body_gyro_\($0)") }
    var out = UCISplit()
    out.activities = try matrix(base.appendingPathComponent("y_\(split).txt")).map { Int($0[0]) }
    out.subjects = try matrix(base.appendingPathComponent("subject_\(split).txt")).map { Int($0[0]) }
    for i in out.activities.indices {
        let window = (0..<t[0][i].count).map { j in
            MotionSample(totalAcc: SIMD3(t[0][i][j], t[1][i][j], t[2][i][j]),
                         bodyAcc: SIMD3(b[0][i][j], b[1][i][j], b[2][i][j]),
                         gyro: SIMD3(g[0][i][j], g[1][i][j], g[2][i][j]))
        }
        out.data.x.append(FeatureExtractor.features(from: window))
        out.data.y.append(ergoClass(out.activities[i]))
        if keepWindows { out.windows.append(window) }
    }
    print("  \(split): \(out.data.x.count) windows from \(Set(out.subjects).count) subjects")
    return out
}

/// Builds one continuous recording per class from the TEST subjects: the longest run of
/// consecutive windows with the same subject and activity. UCI-HAR windows overlap by 50 %,
/// so each next window contributes its last 64 new samples.
func demoStreams(from test: UCISplit, windowsPerStream: Int = 20) -> UCIDemoStreams {
    let wanted: [(name: String, activity: Int, uciName: String)] =
        [("sitting", 4, "SITTING"), ("standing", 5, "STANDING"), ("active", 1, "WALKING")]
    var streams: [String: UCIDemoStreams.Stream] = [:]
    for w in wanted {
        var bestStart = 0, bestLength = 0, i = 0
        while i < test.activities.count {
            guard test.activities[i] == w.activity else { i += 1; continue }
            var j = i
            while j + 1 < test.activities.count, test.activities[j + 1] == w.activity,
                  test.subjects[j + 1] == test.subjects[i] { j += 1 }
            if j - i + 1 > bestLength { bestStart = i; bestLength = j - i + 1 }
            i = j + 1
        }
        guard bestLength > 0 else { continue }
        var samples = test.windows[bestStart]
        for k in 1..<max(1, min(bestLength, windowsPerStream)) {
            samples += test.windows[bestStart + k].suffix(FeatureExtractor.hopSize)
        }
        streams[w.name] = UCIDemoStreams.Stream(uciActivity: w.uciName, subject: test.subjects[bestStart], samples: samples)
        print("  demo \(w.uciName): test subject \(test.subjects[bestStart]), \(samples.count) samples")
    }
    return UCIDemoStreams(streams: streams)
}

func timed<T>(_ label: String, _ work: () throws -> T) rethrows -> (T, Double) {
    print("▶︎ \(label)…")
    let start = Date()
    let result = try work()
    let s = Date().timeIntervalSince(start)
    print(String(format: "  done in %.1f s", s))
    return (result, s)
}

// MARK: - CoreML (deployed models)

#if canImport(CreateML)
struct CoreMLResult {
    var evaluation: ModelEvaluation
    var predicted: [Int]
}

func dataTable(_ d: LabeledData) throws -> MLDataTable {
    var columns: [String: MLDataValueConvertible] = [:]
    for (j, name) in FeatureExtractor.featureNames.enumerated() { columns[name] = d.x.map { $0[j] } }
    columns["label"] = d.y.map { classes[$0] }
    return try MLDataTable(dictionary: columns)
}

/// Writes the model as .mlmodel, compiles it with CoreML and evaluates the COMPILED
/// model on the held-out subjects — exactly what the app runs.
func exportAndEvaluate(out: URL, id: String, name: String, trainingSeconds: Double, test: LabeledData,
                       write: (URL) throws -> Void) throws -> CoreMLResult {
    try? FileManager.default.removeItem(at: out)
    try write(out)
    let model = try MLModel(contentsOf: try MLModel.compileModel(at: out))
    let labelName = model.modelDescription.predictedFeatureName ?? "label"
    let start = Date()
    let predicted = try test.x.map { row -> Int in
        let input = try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues:
            zip(FeatureExtractor.featureNames, row.map { MLFeatureValue(double: $0) })))
        let label = try model.prediction(from: input).featureValue(for: labelName)?.stringValue ?? ""
        return classes.firstIndex(of: label) ?? 0
    }
    let micros = Date().timeIntervalSince(start) * 1e6 / Double(max(1, test.x.count))
    print("  ✔︎ \(out.lastPathComponent)")
    return CoreMLResult(evaluation: Evaluation.evaluate(id: id, name: name, predicted: predicted, y: test.y, classes: classes,
                                                        trainingSeconds: trainingSeconds, micros: micros),
                        predicted: predicted)
}

func trainCoreMLModels(train: LabeledData, test: LabeledData, trees: Int, depth: Int,
                       modelsDir: URL) throws -> (rf: CoreMLResult, lr: CoreMLResult) {
    let table = try dataTable(train)
    let features = FeatureExtractor.featureNames
    func metadata(_ text: String) -> MLModelMetadata {
        MLModelMetadata(author: "ErgoTrainer", shortDescription: text, version: "1.0")
    }

    let (rf, rfSeconds) = try timed("CreateML Random Forest → CoreML") {
        try MLRandomForestClassifier(trainingData: table, targetColumn: "label", featureColumns: features,
                                     parameters: .init(maxDepth: depth, maxIterations: trees))
    }
    let rfResult = try exportAndEvaluate(out: modelsDir.appendingPathComponent("ErgoMotionRF.mlmodel"),
                                         id: "coreml-rf", name: "RF · CoreML", trainingSeconds: rfSeconds, test: test) {
        try rf.write(to: $0, metadata: metadata("Random Forest posture classifier: sitting / standing / active"))
    }

    let (lr, lrSeconds) = try timed("CreateML Logistic Regression → CoreML") {
        try MLLogisticRegressionClassifier(trainingData: table, targetColumn: "label", featureColumns: features,
                                           parameters: .init(maxIterations: 300, l2Penalty: 0.01, featureRescaling: true))
    }
    let lrResult = try exportAndEvaluate(out: modelsDir.appendingPathComponent("ErgoMotionLR.mlmodel"),
                                         id: "coreml-lr", name: "LR · CoreML", trainingSeconds: lrSeconds, test: test) {
        try lr.write(to: $0, metadata: metadata("Multinomial logistic regression baseline: sitting / standing / active"))
    }
    return (rfResult, lrResult)
}
#endif

// MARK: - Report

func markdown(_ r: ModelMetricsReport) -> String {
    let f = { (x: Double) in String(format: "%.3f", x) }
    var md = "# ErgoMotion — Model Performance Report\n\n"
    md += "Dataset: \(r.dataset) · \(r.trainSamples) train / \(r.testSamples) test windows (subject-disjoint) · \(r.featureCount) features\n\n"
    md += "| Model | Test accuracy | Macro F1 | CV accuracy (mean ± sd) | Train s | Inference µs |\n|---|---|---|---|---|---|\n"
    for m in r.models {
        let cv = m.crossValidationAccuracies
        let mean = cv.isEmpty ? 0 : cv.reduce(0, +) / Double(cv.count)
        let sd = cv.isEmpty ? 0 : (cv.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Double(cv.count)).squareRoot()
        md += "| \(m.name) | \(f(m.accuracy)) | \(f(m.macroF1)) | \(cv.isEmpty ? "–" : "\(f(mean)) ± \(f(sd))") | "
        md += String(format: "%.1f | %.1f |\n", m.trainingSeconds, m.meanInferenceMicros)
    }
    if let oob = r.randomForestOOBAccuracy { md += "\nRandom-forest out-of-bag accuracy: \(f(oob))\n" }
    for m in r.models {
        md += "\n## \(m.name)\n\n| Class | Precision | Recall | F1 | n |\n|---|---|---|---|---|\n"
        for c in m.perClass { md += "| \(c.label) | \(f(c.precision)) | \(f(c.recall)) | \(f(c.f1)) | \(c.support) |\n" }
        md += "\nConfusion (rows = actual): " + m.confusion.map { "\($0)" }.joined(separator: " ") + "\n"
    }
    md += "\n## Top features (Gini importance)\n\n"
    for s in r.featureImportance { md += "- \(s.name): \(f(s.importance))\n" }
    for t in [r.coreMLMcnemar, r.mcnemar].compactMap({ $0 }) {
        md += "\n## McNemar (\(t.reference) vs \(t.challenger))\n\nb = \(t.b), c = \(t.c), χ² = \(f(t.chiSquared)), p = \(String(format: "%.3g", t.pValue)) → "
        md += t.pValue < 0.05 ? "significant at α = 0.05\n" : "not significant at α = 0.05\n"
    }
    return md
}

// MARK: - Main

do {
    let o = parseOptions()
    let resources = o.root.appendingPathComponent("ErgoMotion/Resources")
    let reports = o.root.appendingPathComponent("Reports")
    for d in [resources, reports, o.root.appendingPathComponent("ErgoMotion/MLModels")] { try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true) }

    print("▶︎ Loading UCI-HAR")
    let train = try loadUCI("train", dir: o.dataDir!).data
    let testSplit = try loadUCI("test", dir: o.dataDir!, keepWindows: true)
    let test = testSplit.data

    let dataset = "UCI-HAR (raw inertial signals)"
    let start = Date()
    var outcome = TrainingPipeline.run(train: train, test: test, dataset: dataset,
                                       rf: RandomForest.Parameters(treeCount: o.trees, maxDepth: o.depth),
                                       folds: o.folds) { step, fraction in
        print(String(format: "▶︎ [%3.0f%%] %@  (%.0f s)", fraction * 100, step, Date().timeIntervalSince(start)))
    }
    #if canImport(CreateML)
    let coreML = try trainCoreMLModels(train: train, test: test, trees: o.trees, depth: o.depth,
                                       modelsDir: o.root.appendingPathComponent("ErgoMotion/MLModels"))
    outcome.report.models.insert(contentsOf: [coreML.rf.evaluation, coreML.lr.evaluation], at: 0)
    outcome.report.coreMLMcnemar = Evaluation.mcnemar(truth: test.y, reference: coreML.rf.predicted,
                                                      challenger: coreML.lr.predicted,
                                                      referenceName: "RF · CoreML", challengerName: "LR · CoreML")
    #else
    print("⚠︎ CreateML is not available — run the trainer on macOS to export the CoreML models.")
    #endif
    let report = outcome.report

    try outcome.bundle.write(to: resources.appendingPathComponent("ErgoModels.json"))
    try JSONCoding.encoder().encode(report).write(to: resources.appendingPathComponent("ModelMetrics.json"))
    print("▶︎ Exporting UCI-HAR demo recordings for the app")
    try demoStreams(from: testSplit).write(to: resources.appendingPathComponent("UCIDemoStreams.json"))
    let md = markdown(report)
    try md.write(to: reports.appendingPathComponent("performance_report.md"), atomically: true, encoding: .utf8)
    print("\n" + md + "\n✔︎ CoreML models, Swift models and report written — re-open ErgoMotion.xcodeproj and run.")
} catch {
    print("✘ \(error)")
    exit(1)
}
