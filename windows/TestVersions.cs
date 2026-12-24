using System;
using System.IO;

class TestVersions
{
    static void Main(string[] args)
    {
        var current = new Version(Product.Version);
        if (!WindowsRelease.History().StartsWith(Product.Version)) throw new Exception("History mismatch");
        if (args.Length == 2) {
            var published = WindowsRelease.Latest(File.ReadAllText(args[0]), new Version("1.0.0"));
            if (published == null || published.Number != current || !published.Verify(args[1]))
                throw new Exception("Published installer did not match");
            Console.WriteLine("Verified " + published.Url);
            return;
        }
        const string asset = @"""assets"":[{""name"":""OsBIM-Setup-x64.exe"",""state"":""uploaded""}]";
        string feed = "[{\"tag_name\":\"win-v1.10.0\"," + asset +
            "},{\"tag_name\":\"win-v1.9.9\"," + asset +
            "},{\"tag_name\":\"mac-v7.0.0\"," + asset +
            "},{\"tag_name\":\"win-v8.0.0\",\"draft\":true," + asset +
            "},{\"tag_name\":\"win-v9.0.0\",\"prerelease\":true," + asset +
            "},{\"tag_name\":\"win-v10.0.0\",\"assets\":[]}]";
        var latest = WindowsRelease.Latest(feed, new Version("1.0.0"));
        if (latest.Number.ToString() != "1.10.0" || WindowsRelease.Latest(feed,latest.Number) != null)
            throw new Exception("Release selection failed");
        var temp = Path.GetTempFileName();
        try {
            latest.Digest = "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
            if (!latest.Verify(temp)) throw new Exception("Digest mismatch");
            File.WriteAllText(temp, "changed");
            if (latest.Verify(temp)) throw new Exception("Changed file passed");
        } finally { File.Delete(temp); }
        Console.WriteLine("Version tests passed");
    }
}
