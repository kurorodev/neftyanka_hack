using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

[assembly: System.Reflection.AssemblyTitle("Ось BIM")]
[assembly: System.Reflection.AssemblyProduct("Ось BIM")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]

sealed class Workstation : Form
{
    readonly WebView2 view = new WebView2 { Dock = DockStyle.Fill, Visible = false };
    readonly bool smoke;
    readonly string profile = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OsBIM");
    Process server;
    bool closing;

    [STAThread]
    static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Workstation(Array.IndexOf(args, "--smoke-test") >= 0));
        return Environment.ExitCode;
    }

    Workstation(bool smokeTest)
    {
        smoke = smokeTest;
        Text = "Ось BIM";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        WindowState = FormWindowState.Maximized;
        MinimumSize = new Size(800, 600);
        BackColor = Color.FromArgb(29, 34, 41);
        Controls.Add(view);
        Controls.Add(new Label {
            Dock = DockStyle.Fill, ForeColor = Color.White, Font = new Font("Segoe UI", 16),
            Text = "Ось BIM    ·    Загрузка рабочей станции…", TextAlign = ContentAlignment.MiddleCenter
        });
        Shown += Start;
    }

    void Log(string message)
    {
        if (String.IsNullOrEmpty(message)) return;
        try {
            File.AppendAllText(Path.Combine(profile, "desktop.log"),
                DateTime.Now.ToString("s") + " " + message + Environment.NewLine);
        } catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    void Fail(Exception error)
    {
        if (closing) return;
        Environment.ExitCode = 1;
        Log(error.ToString());
        if (!smoke) MessageBox.Show(this, error.Message + "\n\nЖурнал — " +
            Path.Combine(profile, "desktop.log"), Text, MessageBoxButtons.OK, MessageBoxIcon.Error);
        Close();
    }

    async Task<int> StartServer()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        var start = new ProcessStartInfo(Path.Combine(root, @"runtime\python.exe"), @"-B -X utf8 app\server.py") {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true,
            StandardErrorEncoding = System.Text.Encoding.UTF8
        };
        server = Process.Start(start);
        server.ErrorDataReceived += (sender, e) => Log(e.Data);
        server.BeginErrorReadLine();
        var ready = server.StandardOutput.ReadLineAsync();
        int port;
        if (await Task.WhenAny(ready, Task.Delay(90000)) != ready ||
            !Int32.TryParse(await ready, out port) || port < 1 || port > 65535)
            throw new Exception("Не удалось запустить обработку сканов. Проверьте установку Visual C++ x64.");
        // Drain progress output for the lifetime of the process.
        DrainOutput(server);
        return port;
    }

    async void DrainOutput(Process process)
    {
        try {
            while (await process.StandardOutput.ReadLineAsync() != null) { }
            if (!closing) Fail(new Exception("Служба обработки сканов завершила работу."));
        } catch (Exception ex) { Fail(ex); }
    }

    async void Start(object sender, EventArgs args)
    {
        try {
            Directory.CreateDirectory(profile);
            var port = await StartServer();
            if (closing) return;
            var url = "http://127.0.0.1:" + port + "/";
            var env = await CoreWebView2Environment.CreateAsync(null, Path.Combine(profile, "WebView2"));
            if (closing) return;
            await view.EnsureCoreWebView2Async(env);
            if (closing) return;
            var browser = view.CoreWebView2;
            browser.Settings.IsStatusBarEnabled = false;
            browser.NavigationStarting += (s, e) => e.Cancel = !e.Uri.StartsWith(url, StringComparison.Ordinal);
            browser.NewWindowRequested += (s, e) => e.Handled = true;
            browser.DownloadStarting += Save;
            browser.DocumentTitleChanged += (s, e) => Text = browser.DocumentTitle;
            browser.NavigationCompleted += async (s, e) => {
                if (closing) return;
                try {
                    if (!e.IsSuccess) throw new Exception("Не удалось открыть рабочую станцию. " + e.WebErrorStatus);
                    view.Visible = true;
                    view.Focus();
                    if (smoke) {
                        var ok = await browser.ExecuteScriptAsync(
                            "!!document.querySelector('#view').getContext('webgl2') && " +
                            "!!document.querySelector('#workshop:not([hidden])') && !!document.querySelector('#fileIn')");
                        if (ok != "true") throw new Exception("WebGL2 или импорт недоступен.");
                        Close();
                    }
                } catch (Exception ex) { Fail(ex); }
            };
            browser.Navigate(url + "?import=1");
        } catch (WebView2RuntimeNotFoundException) {
            Fail(new Exception("Установите Microsoft Edge WebView2 Runtime и заново откройте Ось BIM."));
        } catch (Exception ex) { Fail(ex); }
    }

    void Save(object sender, CoreWebView2DownloadStartingEventArgs e)
    {
        var deferral = e.GetDeferral();
        e.Handled = true;
        BeginInvoke((Action)delegate {
            try {
                using (var dialog = new SaveFileDialog { FileName = Path.GetFileName(e.ResultFilePath),
                    Title = "Сохранить результат", RestoreDirectory = true }) {
                    if (dialog.ShowDialog(this) == DialogResult.OK) e.ResultFilePath = dialog.FileName;
                    else e.Cancel = true;
                }
            } finally { deferral.Complete(); }
        });
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        closing = true;
        if (server != null) {
            server.StandardInput.Close();
            if (!server.WaitForExit(2000)) server.Kill();
            server.Dispose();
        }
        base.OnFormClosing(e);
    }
}
