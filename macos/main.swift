import AppKit
import WebKit
import Sparkle

@MainActor
final class Workstation: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate {
    private let testing = CommandLine.arguments.contains("--smoke-test")
    private let server = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var updater: SPUStandardUpdaterController!
    private var window: NSWindow!
    private var view: WKWebView!
    private var port: Int?
    private var stopping = false
    private var transfers: [ObjectIdentifier: (temporary: URL, destination: URL)] = [:]

    func applicationDidFinishLaunching(_ notification: Notification) {
        updater = SPUStandardUpdaterController(startingUpdater: !testing, updaterDelegate: nil, userDriverDelegate: nil)
        let menu = NSMenu()
        let appMenu = NSMenu()
        menu.addItem(withTitle: "Ось BIM", action: nil, keyEquivalent: "").submenu = appMenu
        appMenu.addItem(withTitle: "О программе «Ось BIM»", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(withTitle: "Проверить обновления…", action: #selector(SPUStandardUpdaterController.checkForUpdates(_:)), keyEquivalent: "").target = updater
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Скрыть Ось BIM", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(withTitle: "Завершить Ось BIM", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = NSMenu(title: "Файл")
        menu.addItem(withTitle: file.title, action: nil, keyEquivalent: "").submenu = file
        file.addItem(withTitle: "Открыть скан…", action: #selector(openScan), keyEquivalent: "o").target = self
        if FileManager.default.fileExists(atPath: plantFolder.appendingPathComponent("source.json").path) {
            file.addItem(withTitle: "Вся площадка КУ-2", action: #selector(openPlant), keyEquivalent: "k").target = self
            file.addItem(withTitle: "Показать файлы КУ-2 в Finder", action: #selector(revealPlant), keyEquivalent: "").target = self
        }
        if FileManager.default.fileExists(atPath: nanoFolder.appendingPathComponent("01-KU2-layout-local.ifc").path) {
            file.addItem(withTitle: "Пример для nanoCAD · показать в Finder", action: #selector(revealNano), keyEquivalent: "").target = self
        }
        file.addItem(withTitle: "Чертежи", action: #selector(openDrawings), keyEquivalent: "O").target = self
        file.addItem(withTitle: "Закрыть", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let edit = NSMenu(title: "Правка")
        menu.addItem(withTitle: edit.title, action: nil, keyEquivalent: "").submenu = edit
        for (label, action, key) in [("Вырезать","cut:","x"),("Копировать","copy:","c"),("Вставить","paste:","v"),("Выделить всё","selectAll:","a")] {
            edit.addItem(withTitle: label, action: Selector(action), keyEquivalent: key)
        }
        NSApp.mainMenu = menu
        let frame = (NSScreen.main?.visibleFrame ?? NSRect(x:0, y:0, width:1280, height:800)).insetBy(dx: 24, dy: 28)
        window = NSWindow(contentRect: frame, styleMask: [.titled,.resizable,.closable,.miniaturizable], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 800, height: 560)
        window.title = "Ось BIM — Загрузка…"
        let config = WKWebViewConfiguration()
        config.preferences.isElementFullscreenEnabled = true
        view = WKWebView(frame: .zero, configuration: config)
        view.uiDelegate = self
        view.navigationDelegate = self
        window.contentView = view
        view.loadHTMLString("<body style='background:#202932;color:white;font:18px system-ui;display:grid;place-items:center'>Загрузка рабочей станции…</body>", baseURL: nil)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        do {
            try launch()
        } catch { fail(error.localizedDescription) }
    }

    private func launch() throws {
        let root = Bundle.main.resourceURL!
        server.executableURL = root.appendingPathComponent("python/bin/python3")
        server.arguments = ["-E", "-s", "-B", "-X", "utf8", "app/server.py"]
        server.currentDirectoryURL = root
        server.standardInput = input
        server.standardOutput = output
        let logs = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Logs/OsBIM")
        try FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        let log = logs.appendingPathComponent("desktop.log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        server.standardError = try FileHandle(forWritingTo: log)
        server.terminationHandler = { _ in
            DispatchQueue.main.async { [weak self] in
                self?.fail("Служба обработки остановилась. Журнал — ~/Library/Logs/OsBIM/desktop.log")
            }
        }
        try server.run()
        let reader = output.fileHandleForReading
        DispatchQueue.global().async {
            var pending = Data()
            while true {
                let chunk = reader.availableData
                if chunk.isEmpty { break }
                pending.append(chunk)
                while let end = pending.firstIndex(of: 10) {
                    let line = String(decoding: pending[..<end], as: UTF8.self)
                    pending.removeSubrange(...end)
                    if let number = Int(line) {
                        DispatchQueue.main.async { self.connect(number) }
                    }
                }
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now()+90) {
            if self.port == nil { self.fail("Сервер не ответил за 90 секунд.") }
        }
    }

    private func connect(_ number: Int) {
        guard port == nil, !stopping, (1...65535).contains(number) else { return }
        port = number
        let mode = CommandLine.arguments.contains("--plant") ? "&plant" : CommandLine.arguments.contains("--drawings") ? "&drawings" : ""
        view.load(URLRequest(url: URL(string: "http://127.0.0.1:\(number)/?import=1\(mode)")!))
    }

    private var plantFolder: URL {
        Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("plant")
    }

    private var nanoFolder: URL {
        plantFolder.deletingLastPathComponent().appendingPathComponent("nanoCAD-linux")
    }

    @objc func revealNano() {
        NSWorkspace.shared.open(nanoFolder)
    }

    @objc func revealPlant() {
        NSWorkspace.shared.open(plantFolder)
    }

    @objc func openPlant() {
        view.evaluateJavaScript("""
            document.getElementById('drawingDesk')?.close();
            { const project = document.getElementById('plant');
            if (project && !project.hidden) project.click();
            else document.getElementById('upload')?.click(); }
            """)
    }

    @objc func openScan() {
        view.evaluateJavaScript("""
            document.getElementById('drawingDesk')?.close();
            document.getElementById('upload')?.click();
            """)
    }

    @objc func openDrawings() {
        view.evaluateJavaScript("""
            if (!document.getElementById('drawingDesk')?.open)
                document.getElementById('openDrawing')?.click();
            """)
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = "Ось BIM"
        alert.informativeText = message
        alert.addButton(withTitle: "Продолжить")
        alert.addButton(withTitle: "Отмена")
        alert.beginSheetModal(for: window) { answer in completionHandler(answer == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        let local = url.scheme == "http" && url.host == "127.0.0.1" && url.port == port
        if action.shouldPerformDownload && (url.scheme == "blob" || local) {
            decisionHandler(.download)
            return
        }
        if local && action.targetFrame == nil && url.path == "/drawing/KU02.pdf" {
            NSWorkspace.shared.open(Bundle.main.resourceURL!.appendingPathComponent("app/drawings/KU02.pdf"))
            decisionHandler(.cancel)
            return
        }
        decisionHandler(local || url.absoluteString == "about:blank" ? .allow : .cancel)
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.beginSheetModal(for: window) { answer in completionHandler(answer == .OK ? panel.urls : nil) }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.beginSheetModal(for: window) { response in
            guard response == .OK, let target = panel.url else { completionHandler(nil); return }
            let temp = target.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).part")
            self.transfers[ObjectIdentifier(download)] = (temp, target)
            completionHandler(temp)
        }
    }

    func downloadDidFinish(_ download: WKDownload) {
        guard let files = transfers.removeValue(forKey: ObjectIdentifier(download)) else { return }
        let fm = FileManager.default
        do {
            if fm.fileExists(atPath: files.destination.path) {
                _ = try fm.replaceItemAt(files.destination, withItemAt: files.temporary)
            } else {
                try fm.moveItem(at: files.temporary, to: files.destination)
            }
        } catch {
            try? fm.removeItem(at: files.temporary)
            NSAlert(error: error).runModal()
        }
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        guard let files = transfers.removeValue(forKey: ObjectIdentifier(download)) else { return }
        try? FileManager.default.removeItem(at: files.temporary)
        NSAlert(error: error).runModal()
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard webView.url?.host == "127.0.0.1" else { return }
        window.title = "Ось BIM"
        if testing && CommandLine.arguments.contains("--plant") {
            checkImport(45)
        } else if testing {
            webView.evaluateJavaScript("""
                if (!document.querySelector('#view').getContext('webgl2') ||
                    !document.querySelector('#workshop:not([hidden])')) throw Error('WebGL / import')
                document.querySelector('#workshop').click()
                """) { _, error in
                if let error { self.fail(error.localizedDescription) }
                else { self.checkImport(180) }
            }
        }
    }

    private func checkImport(_ retries: Int) {
        view.evaluateJavaScript("document.querySelector('#jobState').textContent + ' ' + document.querySelector('#jobStatus').textContent") { value, error in
            let status = value as? String ?? ""
            if status.contains("Готово") && status.contains("IFC") {
                print(status)
                if CommandLine.arguments.contains("--plant") {
                    self.view.evaluateJavaScript("""
                        !!data.plant && layers.surface && data.surface.triangles > 0 &&
                        !document.body.classList.contains('empty') && document.querySelector('#view').clientWidth > 0 &&
                        ifcIds.size > 0 && ifcIds.size === data.objects.length
                        """) { result, error in
                        if result as? Bool == true { NSApp.terminate(nil) }
                        else { self.fail(error?.localizedDescription ?? "Plant scene failed") }
                    }
                } else {
                    self.openDrawings()
                    self.checkDrawings(45)
                }
            } else if retries == 0 || error != nil { self.fail("Import failed \(status)") }
            else { DispatchQueue.main.asyncAfter(deadline: .now()+1) { self.checkImport(retries-1) } }
        }
    }

    private func checkDrawings(_ retries: Int) {
        view.evaluateJavaScript("""
            (() => {
                const d = document.getElementById('drawingFrame')?.contentDocument;
                if (d?.body?.classList.contains('noPlan') && d.querySelector('#demo')?.onclick && !d.body.dataset.started) {
                    d.body.dataset.started = 'true';
                    d.querySelector('#demo').click();
                }
                return d?.querySelector('#counts')?.textContent?.includes('455') &&
                       !!d.querySelector('#view canvas') && d.querySelector('#overlayScan')?.disabled === false;
            })()
            """) { value, error in
            if value as? Bool == true {
                print("Drawing workspace and scan bridge OK")
                NSApp.terminate(nil)
            } else if retries == 0 { self.fail(error?.localizedDescription ?? "Drawing workspace failed") }
            else { DispatchQueue.main.asyncAfter(deadline: .now()+1) { self.checkDrawings(retries-1) } }
        }
    }

    private func fail(_ message: String) {
        guard !stopping else { return }
        stopping = true
        if testing { fputs(message + "\n", stderr); exit(1) }
        let alert = NSAlert()
        alert.messageText = "Ось BIM"
        alert.informativeText = message
        alert.runModal()
        NSApp.terminate(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) {
        stopping = true
        input.fileHandleForWriting.closeFile()
        for files in transfers.values { try? FileManager.default.removeItem(at: files.temporary) }
    }
}

@main
struct Main {
    @MainActor static func main() {
        let app = NSApplication.shared
        let delegate = Workstation()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { app.run() }
    }
}
