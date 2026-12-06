import SwiftUI
import UserNotifications

@main
struct ErgoMotionApp: App {
    @State private var monitor = PostureMonitor()
    private let notificationDelegate = BannerDelegate()

    init() { UNUserNotificationCenter.current().delegate = notificationDelegate }

    var body: some Scene {
        WindowGroup {
            TabView {
                MonitorView().tabItem { Label("Monitor", systemImage: "waveform.path.ecg") }
                ModelsView().tabItem { Label("Models", systemImage: "chart.bar.xaxis") }
                SettingsView().tabItem { Label("Settings", systemImage: "gearshape") }
            }
            .environment(monitor)
            .task { _ = try? await UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) }
        }
    }
}

/// Shows the micro-break banner even while the app is open.
final class BannerDelegate: NSObject, UNUserNotificationCenterDelegate {
    func userNotificationCenter(_ center: UNUserNotificationCenter,
                                willPresent notification: UNNotification) async -> UNNotificationPresentationOptions {
        [.banner, .list, .sound]
    }
}
