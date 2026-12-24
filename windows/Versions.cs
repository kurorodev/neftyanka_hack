using System;
using System.IO;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

internal sealed class WindowsRelease
{
    internal const string Repository = "https://github.com/kurorodev/neftyanka_hack";
    internal const string Feed = "https://api.github.com/repos/kurorodev/neftyanka_hack/releases?per_page=100";
    internal const string Installer = "OsBIM-Setup-x64.exe";
    internal Version Number;
    internal string Digest;
    internal string Url { get { return Repository + "/releases/download/win-v" + Number + "/" + Installer; } }

    public sealed class Asset {
        public string name { get; set; }
        public string state { get; set; }
        public string digest { get; set; }
    }
    public sealed class Release {
        public string tag_name { get; set; }
        public bool prerelease { get; set; }
        public bool draft { get; set; }
        public Asset[] assets { get; set; }
    }

    internal static WindowsRelease Latest(string json, Version installed)
    {
        WindowsRelease latest = null;
        var releases = new JavaScriptSerializer().Deserialize<Release[]>(json);
        foreach (var release in releases) {
            if (release.draft || release.prerelease || release.assets == null) continue;
            var match = Regex.Match(release.tag_name ?? "", @"\Awin-v(\d+\.\d+\.\d+)\z");
            Version version;
            if (!match.Success || !Version.TryParse(match.Groups[1].Value, out version)
                || version <= installed || (latest != null && version <= latest.Number)) continue;
            foreach (var asset in release.assets) {
                if (asset.name != Installer || asset.state != "uploaded") continue;
                latest = new WindowsRelease { Number = version, Digest = asset.digest };
                break;
            }
        }
        return latest;
    }

    internal bool Verify(string path)
    {
        using (var stream = File.OpenRead(path))
        using (var sha = SHA256.Create()) {
            var hex = BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "");
            return String.Equals("sha256:" + hex, Digest, StringComparison.OrdinalIgnoreCase);
        }
    }

    internal static string History()
    {
        using (var reader = new StreamReader(typeof(WindowsRelease).Assembly.GetManifestResourceStream("history"), Encoding.UTF8))
            return reader.ReadToEnd();
    }
}

internal sealed class ReleaseClient : WebClient
{
    internal ReleaseClient()
    {
        Encoding = Encoding.UTF8;
        Headers[HttpRequestHeader.UserAgent] = "OsBIM-Windows/" + Product.Version;
    }

    protected override WebRequest GetWebRequest(Uri uri)
    {
        var request = base.GetWebRequest(uri);
        request.Timeout = 20000;
        return request;
    }
}
