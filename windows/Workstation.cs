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

sealed class Workstation : Form
{
    readonly WebView2 view = new WebView2 { Dock = DockStyle.Fill, Visible = false };
    readonly bool smoke;
    readonly string profile = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OsBIM");
    Process server;
    bool closing;
    ReleaseClient checking;
    const string Caption = "Ось BIM " + Product.Version;
    string WindowTitle { get { return Caption + " · сборка " + Product.Build; } }

    async Task CheckUpdates()
    {
        if (checking != null || closing) return;
        var client = new ReleaseClient();
        checking = client;
        Text = "Проверка обновлений…";
        string temp = null;
        try {
            var json = await client.DownloadStringTaskAsync(new Uri(WindowsRelease.Feed));
            if (closing) return;
            var release = WindowsRelease.Latest(json, new Version(Product.Version));
            if (release == null) {
                MessageBox.Show(this, "Установлена версия " + Product.Version + ". Более новых выпусков Windows нет.",
                    WindowTitle, MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (String.IsNullOrEmpty(release.Digest))
                throw new InvalidDataException("Нет контрольной суммы установщика.");
            if (MessageBox.Show(this, "Доступна версия " + release.Number +
                    ". Скачать установщик? После загрузки сохраните проект и закройте приложение.",
                    WindowTitle, MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return;
            using (var dialog = new SaveFileDialog { FileName = "OsBIM-" + release.Number + "-x64.exe",
                       Filter = "Установщик Windows (*.exe)|*.exe", Title = "Скачать обновление" }) {
                if (dialog.ShowDialog(this) != DialogResult.OK) return;
                var path = dialog.FileName;
                temp = Path.Combine(Path.GetDirectoryName(path), Guid.NewGuid().ToString("N") + ".part");
                client.DownloadProgressChanged += (sender, args) => {
                    if (!closing) Text = "Обновление " + release.Number + " · " + args.ProgressPercentage + "%";
                };
                await client.DownloadFileTaskAsync(new Uri(release.Url), temp);
                if (closing) return;
                Text = "Проверка установщика…";
                if (!await Task.Run(() => release.Verify(temp)))
                    throw new InvalidDataException("Контрольная сумма установщика не совпадает.");
                if (closing) return;
                if (File.Exists(path)) File.Replace(temp, path, null);
                else File.Move(temp, path);
                temp = null;
                MessageBox.Show(this, "Установщик проверен и сохранён.\n" + path +
                    "\n\nСохраните проект, закройте Ось BIM и запустите скачанный файл.", WindowTitle);
            }
        } catch (Exception ex) {
            if (!closing) {
                Log(ex.ToString());
                MessageBox.Show(this, (ex is InvalidDataException ? ex.Message :
                    "Не удалось получить обновление. Проверьте подключение к GitHub и повторите попытку.") +
                    "\nТекущая версия остаётся доступной.", WindowTitle, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        } finally {
            if (temp != null) {
                try { File.Delete(temp); } catch (Exception ex) { Log(ex.Message); }
            }
            client.Dispose();
            checking = null;
            if (!closing) Text = WindowTitle;
        }
    }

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
        Text = WindowTitle;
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
            await browser.AddScriptToExecuteOnDocumentCreatedAsync("window.osBimVersion='" + Product.Version + "';");
            browser.WebMessageReceived += async (s, e) => {
                if (closing || !e.Source.StartsWith(url, StringComparison.Ordinal)) return;
                if (e.WebMessageAsJson == "\"history\"")
                    MessageBox.Show(this, WindowsRelease.History(), WindowTitle);
                if (e.WebMessageAsJson == "\"updates\"") await CheckUpdates();
            };
            browser.DocumentTitleChanged += (s, e) => {
                if (checking == null && !closing) Text = browser.DocumentTitle.Replace("Ось BIM", WindowTitle);
            };
            browser.NavigationCompleted += async (s, e) => {
                if (closing) return;
                try {
                    if (!e.IsSuccess) throw new Exception("Не удалось открыть рабочую станцию. " + e.WebErrorStatus);
                    view.Visible = true;
                    view.Focus();
                    if (smoke) {
                        var ok = await browser.ExecuteScriptAsync(
                            "!!document.querySelector('#view').getContext('webgl2') && " +
                            "!!document.querySelector('#workshop:not([hidden])') && !!document.querySelector('#fileIn') && " +
                            "document.querySelector('#windowsUpdates').offsetWidth > 0 && " +
                            "!!document.querySelector('[data-command=updates]')");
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
        if (checking != null) checking.CancelAsync();
        if (server != null) {
            server.StandardInput.Close();
            if (!server.WaitForExit(2000)) server.Kill();
            server.Dispose();
        }
        base.OnFormClosing(e);
    }
}
