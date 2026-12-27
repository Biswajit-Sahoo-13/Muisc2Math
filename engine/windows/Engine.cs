// The Music2Math engine as one small Windows program, for people without Python.
//
// The radio's web page may not read YouTube. This program answers the page at 127.0.0.1:8765, lets
// yt-dlp fetch the sound of one video at a time, and hands it over. It says the same few things as
// src/res_server.py: /api/health, /api/link and /api/stop. tests/test_windows_engine.py holds it to that.
//
// Every Windows has the compiler for it (C# 5):  python tools/build_windows_engine.py
//
// What it never does: run anything a page sends (only the eleven characters that name a video get as
// far as yt-dlp), listen to other computers, or change Windows before somebody pressed "Set it up".
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Music2Math engine")]
[assembly: AssemblyProduct("Music2Math engine")]
[assembly: AssemblyDescription("Lets the radio's web page play YouTube links")]
[assembly: AssemblyCompany("Biswajit Sahoo")]
[assembly: AssemblyCopyright("MIT License")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace Music2Math
{
    /// <summary>Something went wrong that the person at the computer should read.</summary>
    class Trouble : Exception { public Trouble(string words) : base(words) { } }

    static class Links
    {
        static readonly Regex Name = new Regex(@"\A[A-Za-z0-9_-]{11}\z");

        /// <summary>The eleven characters that name a video, or null for anything else.</summary>
        public static string Video(string link)
        {
            Uri u;
            link = (link ?? "").Trim();
            if (!Uri.TryCreate(link.Contains("://") ? link : "https://" + link, UriKind.Absolute, out u)) return null;
            if (u.Scheme != "http" && u.Scheme != "https") return null;
            string host = Regex.Replace(u.Host.ToLowerInvariant(), @"^(www|m|music)\.", ""), found = "";
            if (host == "youtu.be") found = u.AbsolutePath.Substring(1);
            else if (host == "youtube.com" || host == "youtube-nocookie.com")
            {
                foreach (string pair in u.Query.TrimStart('?').Split('&'))
                    if (found == "" && pair.StartsWith("v=")) found = Uri.UnescapeDataString(pair.Substring(2));
                Match m = Regex.Match(u.AbsolutePath, "^/(?:shorts|live|embed)/([^/]+)");
                if (found == "" && m.Success) found = m.Groups[1].Value;
            }
            return Name.IsMatch(found) ? found : null;
        }
    }

    class Song { public byte[] Bytes; public string Kind, Title; }

    /// <summary>yt-dlp: where it is, how it is asked, and where it comes from.</summary>
    class Reader
    {
        const string Releases = "https://github.com/yt-dlp/yt-dlp/releases";
        const int MostMb = 60;                                             // about an hour of sound
        // a second try changes nothing about these
        static readonly Regex Final = new Regex("unavailable|(?<!format is )not available|private|removed|terminated|sign in|members|copyright|country|is live|too long", RegexOptions.IgnoreCase);
        static readonly Dictionary<string, string> Kinds = new Dictionary<string, string> { { ".webm", "audio/webm" }, { ".m4a", "audio/mp4" }, { ".mp4", "audio/mp4" }, { ".opus", "audio/ogg" }, { ".ogg", "audio/ogg" }, { ".mp3", "audio/mpeg" } };

        readonly string own, told;

        /// <param name="folder">where this program keeps its copy</param>
        /// <param name="told">another yt-dlp to use, for the tests</param>
        public Reader(string folder, string told = null) { own = Path.Combine(folder, "yt-dlp.exe"); this.told = told; }

        public string Program { get { return told ?? (File.Exists(own) ? own : OnPath("yt-dlp.exe")); } }

        static string OnPath(string file)
        {
            foreach (string p in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';'))
            {
                try { if (p.Trim() != "" && File.Exists(Path.Combine(p.Trim(), file))) return Path.Combine(p.Trim(), file); }
                catch (ArgumentException) { }                              // a broken entry in PATH
            }
            return null;
        }

        /// <summary>The sound of one video. YouTube turns a request away now and then, and takes the next;
        /// if it keeps refusing, yt-dlp is usually too old, so the second try comes after a look for a newer one.</summary>
        public Song Fetch(string video)
        {
            if (Program == null) throw new Trouble("yt-dlp is not installed on this computer");
            try { return Once(video, false); }
            catch (Trouble e) { if (Final.IsMatch(e.Message)) throw; }
            Renew(TimeSpan.FromDays(1));
            return Once(video, true);
        }

        Song Once(string video, bool second)
        {
            string folder = Path.Combine(Path.GetTempPath(), "m2m-link-" + Guid.NewGuid().ToString("N").Substring(0, 12));
            Directory.CreateDirectory(folder);
            try
            {
                string to = folder.Replace("%", "%%"), node = second ? OnPath("node.exe") : null, said;
                string line = "--ignore-config --no-playlist --no-progress --no-part --no-mtime --force-overwrites --max-filesize " + MostMb + "M --match-filter \"!is_live\""
                    + " -f \"bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio\" --print-to-file after_move:title \"" + to + "\\title.txt\" -o \"" + to + "\\song.%(ext)s\""
                    + (node != null ? " --js-runtimes \"node:" + node + "\"" : "") + " -- https://www.youtube.com/watch?v=" + video;
                if (!Run(line, 240, out said)) throw new Trouble("YouTube took too long to answer; try again");
                foreach (string file in Directory.GetFiles(folder, "song.*"))
                {
                    if (new FileInfo(file).Length == 0) continue;
                    string title = Path.Combine(folder, "title.txt"), kind;
                    title = File.Exists(title) ? File.ReadAllText(title, Encoding.UTF8).Trim() : "";
                    if (title.Length > 120) title = title.Substring(0, 120).Trim();
                    if (!Kinds.TryGetValue(Path.GetExtension(file).ToLowerInvariant(), out kind)) kind = "application/octet-stream";
                    return new Song { Bytes = File.ReadAllBytes(file), Kind = kind, Title = title == "" ? "From YouTube" : title };
                }
                string why = "the video is live, or longer than about an hour (" + MostMb + " MB)";
                foreach (string q in said.Split('\n'))
                    if (q.StartsWith("ERROR")) why = Regex.Replace(q.Trim(), @"^ERROR:\s*(\[[^\]]+\]\s*)?([\w-]{11}:\s*)?", "");
                why = Regex.Split(why, @"\. ")[0].Trim();
                throw new Trouble("YouTube said: " + (why.Length > 200 ? why.Substring(0, 200) : why));
            }
            finally { try { Directory.Delete(folder, true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }
        }

        /// <summary>Runs yt-dlp without a window. False if it took too long; `said` is what it complained about.</summary>
        bool Run(string line, int seconds, out string said)
        {
            var complaint = new StringBuilder();
            using (var p = new Process { StartInfo = new ProcessStartInfo(Program, line) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true, RedirectStandardOutput = true, StandardErrorEncoding = Encoding.UTF8 } })
            {
                p.ErrorDataReceived += delegate(object s, DataReceivedEventArgs e) { if (e.Data != null) lock (complaint) complaint.Append(e.Data).Append('\n'); };
                p.OutputDataReceived += delegate { };
                try { p.Start(); } catch (Win32Exception e) { throw new Trouble("yt-dlp could not be started: " + e.Message); }
                p.BeginErrorReadLine();
                p.BeginOutputReadLine();
                bool ended = p.WaitForExit(seconds * 1000);
                if (ended) p.WaitForExit(); else try { p.Kill(); } catch (InvalidOperationException) { } catch (Win32Exception) { }
                lock (complaint) said = complaint.ToString();
                return ended;
            }
        }

        /// <summary>A yt-dlp from somewhere else that is months old. YouTube has changed since, so the set-up gets our own.</summary>
        public bool Stale()
        {
            if (told != null || Program == null || Program == own) return false;
            try
            {
                using (Process p = Process.Start(new ProcessStartInfo(Program, "--ignore-config --version") { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true }))
                {
                    DateTime made;                                         // the version is the day it was made: 2026.10.21
                    string v = Regex.Match(p.StandardOutput.ReadLine() ?? "", @"\A\d{4}\.\d\d\.\d\d").Value;
                    return !DateTime.TryParseExact(v, "yyyy.MM.dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out made) || DateTime.UtcNow - made > TimeSpan.FromDays(120);
                }
            }
            catch (Win32Exception) { return true; }
        }

        string Stamp { get { return own + ".checked"; } }

        /// <summary>yt-dlp replaces itself with the newest one, if it is ours and nobody looked for that long.</summary>
        public void Renew(TimeSpan after)
        {
            if (told != null || Program != own || (File.Exists(Stamp) && DateTime.UtcNow - File.GetLastWriteTimeUtc(Stamp) < after)) return;
            string said;
            try { File.WriteAllText(Stamp, ""); Run("--ignore-config -U", 180, out said); }
            catch (Trouble) { } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }

        /// <summary>Gets the newest yt-dlp from its own page on GitHub, and keeps it only if its fingerprint is the published one.</summary>
        /// <param name="tell">bytes so far and in all; answers false to stop</param>
        public void Get(Func<long, long, bool> tell, string from = Releases)
        {
            string at = Ask(from + "/latest", false).Headers["Location"] ?? "", tag = at.Substring(at.LastIndexOf('/') + 1), wanted = null;
            if (!Regex.IsMatch(tag, @"\A[0-9][0-9.]{5,24}\z")) throw new Trouble("The page of yt-dlp gave no answer that I understand");
            from += "/download/" + tag + "/";
            using (var r = Ask(from + "SHA2-256SUMS", true))
            using (var text = new StreamReader(r.GetResponseStream()))
                foreach (string q in text.ReadToEnd().Split('\n'))
                    if (Regex.IsMatch(q.Trim(), @"\A[0-9a-fA-F]{64}\s+\*?yt-dlp\.exe\z")) wanted = q.Trim().Substring(0, 64).ToLowerInvariant();
            if (wanted == null) throw new Trouble("The page of yt-dlp names no fingerprint for the file");
            Directory.CreateDirectory(Path.GetDirectoryName(own));
            string part = own + ".new";
            try
            {
                using (var r = Ask(from + "yt-dlp.exe", true))
                using (Stream s = r.GetResponseStream())
                using (var f = File.Create(part))
                using (var sha = SHA256.Create())
                {
                    var box = new byte[65536];
                    long sum = 0;
                    for (int n; (n = s.Read(box, 0, box.Length)) > 0; )
                    {
                        f.Write(box, 0, n);
                        sha.TransformBlock(box, 0, n, null, 0);
                        if (!tell(sum += n, r.ContentLength)) throw new OperationCanceledException();
                    }
                    sha.TransformFinalBlock(box, 0, 0);
                    if (BitConverter.ToString(sha.Hash).Replace("-", "").ToLowerInvariant() != wanted) throw new Trouble("The file that arrived is not the published one, so I did not keep it");
                }
                File.Delete(own);
                File.Move(part, own);
                File.WriteAllText(Stamp, "");
            }
            finally { File.Delete(part); }
        }

        static HttpWebResponse Ask(string address, bool follow)
        {
            var q = (HttpWebRequest)WebRequest.Create(address);
            q.AllowAutoRedirect = follow;
            q.UserAgent = "Music2Math-engine";
            q.Timeout = q.ReadWriteTimeout = 30000;
            return (HttpWebResponse)q.GetResponse();
        }
    }

    /// <summary>What the web page talks to. It listens to this computer only.</summary>
    class Server
    {
        const string Radio = "https://biswajit-sahoo-13.github.io";
        public const string Page = Radio + "/Muisc2Math/";
        public const int Port = 8765;

        readonly Reader reader;
        readonly int port;
        readonly object one = new object();                                // one video at a time
        TcpListener ear;
        long asked = DateTime.UtcNow.Ticks;
        int busy;

        public event Action Stopped;
        public Server(Reader reader, int port) { this.reader = reader; this.port = port; }

        /// <summary>Nobody wanted anything for so long, and nothing is being fetched.</summary>
        public bool Idle(TimeSpan since) { return Interlocked.CompareExchange(ref busy, 0, 0) == 0 && DateTime.UtcNow.Ticks - Interlocked.Read(ref asked) > since.Ticks; }

        public bool Open()
        {
            try { ear = new TcpListener(IPAddress.Loopback, port) { ExclusiveAddressUse = true }; ear.Start(); }
            catch (SocketException) { return false; }
            new Thread(Listen) { IsBackground = true, Name = "ear" }.Start();
            return true;
        }

        public void Close() { try { ear.Stop(); } catch (SocketException) { } }

        /// <summary>YouTube changes often, and an old yt-dlp stops working. Once a week, in a quiet moment, ours looks for a newer one.</summary>
        public void Renew()
        {
            if (!Monitor.TryEnter(one)) return;
            try { reader.Renew(TimeSpan.FromDays(7)); } finally { Monitor.Exit(one); }
        }

        void Listen()
        {
            while (true)
            {
                TcpClient c;
                try { c = ear.AcceptTcpClient(); } catch (SocketException) { return; } catch (ObjectDisposedException) { return; } catch (InvalidOperationException) { return; }
                new Thread(delegate() { using (c) try { Serve(c); } catch (IOException) { } catch (SocketException) { } catch (ObjectDisposedException) { } }) { IsBackground = true }.Start();
            }
        }

        void Serve(TcpClient c)
        {
            c.ReceiveTimeout = 15000;
            c.SendTimeout = 60000;
            Stream s = c.GetStream();
            var head = new List<byte>();
            while (true)
            {
                int b = s.ReadByte();
                if (b < 0 || head.Count > 16384) return;
                head.Add((byte)b);
                int n = head.Count;
                if (n > 3 && head[n - 1] == 10 && head[n - 2] == 13 && head[n - 3] == 10) break;
            }
            string[] lines = Encoding.ASCII.GetString(head.ToArray()).Split(new[] { "\r\n" }, StringSplitOptions.None), first = lines[0].Split(' ');
            if (first.Length < 2) return;
            var has = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 1; i < lines.Length; i++) { int at = lines[i].IndexOf(':'); if (at > 0) has[lines[i].Substring(0, at).Trim()] = lines[i].Substring(at + 1).Trim(); }
            Interlocked.Exchange(ref asked, DateTime.UtcNow.Ticks);
            string path = first[1].Split('?')[0];
            if (first[0] == "OPTIONS") Say(s, 204, "No Content", null, new byte[0], "Access-Control-Allow-Private-Network: true");
            else if (first[0] == "GET" && path == "/api/health") Json(s, 200, "OK", "ok", true, "engine", "m2m-res", "links", reader.Program != null, "program", "windows");
            else if (first[0] == "GET" && path == "/") Say(s, 302, "Found", null, new byte[0], "Location: " + Page);
            else if (first[0] == "POST" && path == "/api/link") Link(s, has);
            else if (first[0] == "POST" && path == "/api/stop")
            {
                // no page can send this header: a browser would have to ask first, and is refused
                if (Of(has, "X-M2M") != "stop") Json(s, 403, "Forbidden", "ok", false, "error", "only the engine's own command can stop it");
                else { Json(s, 200, "OK", "ok", true); End(c, s); if (Stopped != null) Stopped(); return; }
            }
            else Json(s, 404, "Not Found", "ok", false, "error", "not found");
            End(c, s);
        }

        static string Of(Dictionary<string, string> has, string key) { string v; return has.TryGetValue(key, out v) ? v : ""; }

        /// <summary>The sound of a YouTube video. Any page that happens to be open must not make this computer fetch things.</summary>
        void Link(Stream s, Dictionary<string, string> has)
        {
            string origin = Of(has, "Origin"), host = Of(has, "Host"), video = null;
            bool own = origin == "http://" + host && Regex.IsMatch(host, @"\A(127\.0\.0\.1|localhost)(:\d+)?\z");
            if (origin != "" && !own && origin != Radio && !origin.StartsWith("chrome-extension://")) { Json(s, 403, "Forbidden", "ok", false, "error", "this page may not use the engine"); return; }
            int length;
            if (int.TryParse(Of(has, "Content-Length"), out length) && length > 0 && length <= 4096)
            {
                var body = new byte[length];
                int n = 0;
                for (int k; n < length && (k = s.Read(body, n, length - n)) > 0; ) n += k;
                try
                {
                    var q = new JavaScriptSerializer().DeserializeObject(Encoding.UTF8.GetString(body, 0, n)) as Dictionary<string, object>;
                    object url;
                    if (q != null && q.TryGetValue("url", out url)) video = Links.Video(url as string);
                }
                catch (ArgumentException) { }                              // not JSON
                catch (InvalidOperationException) { }
            }
            if (video == null) { Json(s, 400, "Bad Request", "ok", false, "error", "This is not a link to a YouTube video."); return; }
            if (!Monitor.TryEnter(one)) { Json(s, 409, "Conflict", "ok", false, "error", "The engine is still fetching another link."); return; }
            Song song;
            Interlocked.Increment(ref busy);
            try { song = reader.Fetch(video); }
            catch (Exception e) { Json(s, 502, "Bad Gateway", "ok", false, "error", e.Message.TrimEnd('.') + "."); return; }
            finally { Interlocked.Decrement(ref busy); Interlocked.Exchange(ref asked, DateTime.UtcNow.Ticks); Monitor.Exit(one); }
            Say(s, 200, "OK", song.Kind, song.Bytes, "Access-Control-Expose-Headers: X-Song-Name", "X-Song-Name: " + Uri.EscapeDataString(song.Title));
        }

        static void Json(Stream s, int code, string reason, params object[] pairs)
        {
            var d = new Dictionary<string, object>();
            for (int i = 0; i < pairs.Length; i += 2) d[(string)pairs[i]] = pairs[i + 1];
            Say(s, code, reason, "application/json; charset=utf-8", Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(d)));
        }

        static void Say(Stream s, int code, string reason, string kind, byte[] body, params string[] more)
        {
            var h = new StringBuilder("HTTP/1.1 " + code + " " + reason + "\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type\r\n");
            foreach (string q in more) h.Append(q).Append("\r\n");
            if (kind != null) h.Append("Content-Type: ").Append(kind).Append("\r\n");
            if (code != 204) h.Append("Content-Length: ").Append(body.Length).Append("\r\n");
            byte[] head = Encoding.ASCII.GetBytes(h.Append("Connection: close\r\n\r\n").ToString());
            s.Write(head, 0, head.Length);
            s.Write(body, 0, body.Length);
            s.Flush();
        }

        /// <summary>Says goodbye and waits for the other side, or the end of a long answer could be lost.</summary>
        static void End(TcpClient c, Stream s)
        {
            c.Client.Shutdown(SocketShutdown.Send);
            c.ReceiveTimeout = 3000;
            var box = new byte[1024];
            while (s.Read(box, 0, box.Length) > 0) { }
        }

        /// <summary>Which engine answers here? "windows" is this program, "python" the one from the repository, null is none.</summary>
        public static string Who(int port)
        {
            string a = Send(port, "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
            return a == null || !a.Contains("m2m-res") ? null : a.Contains("\"windows\"") ? "windows" : "python";
        }

        public static void AskToStop(int port) { Send(port, "POST /api/stop HTTP/1.1\r\nHost: 127.0.0.1\r\nX-M2M: stop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"); }

        static string Send(int port, string words)
        {
            try
            {
                using (var c = new TcpClient())
                {
                    if (!c.ConnectAsync(IPAddress.Loopback, port).Wait(400)) return null;   // a closed port takes Windows two seconds otherwise
                    c.ReceiveTimeout = 3000;
                    Stream s = c.GetStream();
                    byte[] b = Encoding.ASCII.GetBytes(words);
                    s.Write(b, 0, b.Length);
                    var box = new byte[4096];
                    int n = s.Read(box, 0, box.Length), k;
                    while (n < box.Length && !Encoding.ASCII.GetString(box, 0, n).Contains("}") && (k = s.Read(box, n, box.Length - n)) > 0) n += k;
                    return Encoding.ASCII.GetString(box, 0, n);
                }
            }
            catch (Exception e) { if (e is AggregateException || e is SocketException || e is IOException) return null; throw; }
        }
    }

    /// <summary>What "Set it up" changes in Windows, for this account only, and how it is taken back.</summary>
    static class Home
    {
        // the tests move these three to a corner of their own
        static string scheme = @"Software\Classes\music2math", listed = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Music2Math";
        static string folder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Music2Math");
        public static readonly string Self = Assembly.GetExecutingAssembly().Location;
        public static string Folder { get { return folder; } }
        public static string Program { get { return Path.Combine(folder, "Music2Math-engine.exe"); } }

        /// <summary>A link of this kind only means "start": there is no place in it for anything from a page.</summary>
        public static string Command { get { return "\"" + Program + "\" start"; } }

        public static bool Ready
        {
            get { using (RegistryKey k = Registry.CurrentUser.OpenSubKey(scheme + @"\shell\open\command")) return k != null && (k.GetValue("") as string) == Command && File.Exists(Program); }
        }

        public static void Move()
        {
            Directory.CreateDirectory(Folder);
            if (!string.Equals(Self, Program, StringComparison.OrdinalIgnoreCase)) File.WriteAllBytes(Program, File.ReadAllBytes(Self));
            using (RegistryKey k = Registry.CurrentUser.CreateSubKey(scheme)) { k.SetValue("", "URL:Music2Math engine"); k.SetValue("URL Protocol", ""); }
            using (RegistryKey k = Registry.CurrentUser.CreateSubKey(scheme + @"\shell\open\command")) k.SetValue("", Command);
            using (RegistryKey k = Registry.CurrentUser.CreateSubKey(listed))
            {
                long size = 0;
                foreach (FileInfo f in new DirectoryInfo(Folder).GetFiles()) size += f.Length;
                k.SetValue("DisplayName", "Music2Math engine"); k.SetValue("DisplayVersion", "1.0"); k.SetValue("Publisher", "Biswajit Sahoo"); k.SetValue("DisplayIcon", Program);
                k.SetValue("InstallLocation", Folder); k.SetValue("URLInfoAbout", Server.Page); k.SetValue("UninstallString", "\"" + Program + "\" remove");
                k.SetValue("EstimatedSize", (int)(size / 1024), RegistryValueKind.DWord); k.SetValue("NoModify", 1, RegistryValueKind.DWord); k.SetValue("NoRepair", 1, RegistryValueKind.DWord);
            }
        }

        public static void Leave()
        {
            if (Ready) Registry.CurrentUser.DeleteSubKeyTree(scheme, false);  // not if the engine from the repository has taken it over
            Registry.CurrentUser.DeleteSubKeyTree(listed, false);
            if (!Directory.Exists(Folder)) return;
            foreach (string f in Directory.GetFiles(Folder))
                try { File.Delete(f); }
                catch (UnauthorizedAccessException) { Aside(f); }            // a running program cannot be deleted, but it can move out of the way
                catch (IOException) { Aside(f); }
            try { Directory.Delete(Folder, false); } catch (IOException) { }
        }

        static void Aside(string f) { try { File.Move(f, Path.Combine(Path.GetTempPath(), "m2m-removed-" + Guid.NewGuid().ToString("N") + ".exe")); } catch (IOException) { } catch (UnauthorizedAccessException) { } }
    }

    /// <summary>The first window: it says what will happen, and nothing happens before the button.</summary>
    class Setup : Form
    {
        static readonly Color Ink = Color.FromArgb(23, 17, 13), Orange = Color.FromArgb(227, 104, 58), Paper = Color.FromArgb(251, 244, 228);
        readonly Label says = new Label(), status = new Label();
        readonly Panel bar = new Panel(), done100 = new Panel();
        readonly Button yes = new Button(), no = new Button();
        readonly Reader reader;
        readonly bool need;                                               // is there a yt-dlp to get?
        volatile bool stop;
        bool done;

        public Setup(Reader reader, Icon icon)
        {
            this.reader = reader;
            need = reader.Program == null || reader.Stale();
            SuspendLayout();
            AutoScaleDimensions = new SizeF(96, 96);
            AutoScaleMode = AutoScaleMode.Dpi;
            Text = "Music2Math engine";
            Icon = icon;
            Font = new Font("Segoe UI", 10f);
            BackColor = Paper;
            ForeColor = Ink;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(500, 424);

            var top = new Panel { BackColor = Orange, Bounds = new Rectangle(0, 0, 500, 96) };
            top.Controls.Add(new PictureBox { Image = new Icon(icon, 48, 48).ToBitmap(), SizeMode = PictureBoxSizeMode.Zoom, Bounds = new Rectangle(28, 24, 48, 48) });
            top.Controls.Add(new Label { Text = "Music2Math engine", Font = new Font("Segoe UI Light", 21f), ForeColor = Ink, AutoSize = true, Location = new Point(86, 25) });
            Controls.Add(top);

            says.Bounds = new Rectangle(28, 116, 444, 206);
            says.Text = "The radio's web page may not read YouTube. This small program does it for the page, on your own computer.\r\n\r\n"
                + "Set it up, and it\r\n"
                + (need ? "   \u2022  gets yt-dlp, the free program that reads YouTube\r\n       (about 23 MB, from github.com/yt-dlp)\r\n" : "   \u2022  uses the yt-dlp that is already on this computer\r\n")
                + "   \u2022  lets the radio's page start it; your browser asks first\r\n   \u2022  appears in Windows' list of apps, where you can remove it\r\n\r\n"
                + "YouTube allows copies only with permission: use it for your own videos and for free ones.";
            Controls.Add(says);

            status.Bounds = new Rectangle(28, 324, 444, 22);
            bar.Bounds = new Rectangle(28, 348, 444, 5);
            bar.BackColor = Color.FromArgb(226, 214, 188);
            bar.Controls.Add(done100);
            done100.BackColor = Orange;
            bar.Visible = false;
            Controls.Add(status);
            Controls.Add(bar);

            Dress(yes, "Set it up", new Rectangle(28, 366, 170, 38), Orange);
            Dress(no, "Not now", new Rectangle(208, 366, 110, 38), Color.FromArgb(236, 227, 206));
            yes.Click += delegate { if (done) { Process.Start(Server.Page); Close(); } else Begin(); };
            no.Click += delegate { Close(); };
            AcceptButton = yes;
            CancelButton = no;
            FormClosing += delegate { stop = true; };
            ResumeLayout(false);
        }

        void Dress(Button b, string words, Rectangle at, Color back)
        {
            b.Text = words; b.Bounds = at; b.BackColor = back; b.ForeColor = Ink; b.FlatStyle = FlatStyle.Flat; b.FlatAppearance.BorderSize = 0; b.Font = new Font("Segoe UI Semibold", 10f); b.UseVisualStyleBackColor = false;
            Controls.Add(b);
        }

        void Tell(string words) { if (!stop) try { BeginInvoke((Action)delegate { status.Text = words; }); } catch (InvalidOperationException) { } }

        void Begin()
        {
            yes.Enabled = false;
            stop = false;
            new Thread(delegate()
            {
                string trouble = null;
                try
                {
                    if (need)
                    {
                        Tell("Asking for the newest yt-dlp\u2026");
                        int last = -1;
                        reader.Get(delegate(long now, long all)
                        {
                            int part = all > 0 ? (int)(100 * now / all) : 0;
                            if (part != last && !stop) { last = part; BeginInvoke((Action)delegate { bar.Visible = true; done100.Bounds = new Rectangle(0, 0, bar.Width * Math.Min(100, part) / 100, bar.Height); status.Text = "Getting yt-dlp: " + (now / 1048576.0).ToString("0.0") + " of " + (all / 1048576.0).ToString("0.0") + " MB"; }); }
                            return !stop;
                        });
                    }
                    if (stop) return;
                    Home.Move();
                    Engine.Free();                                          // the copy that stays takes over from here
                    Process.Start(new ProcessStartInfo(Home.Program, "start") { UseShellExecute = false });
                }
                catch (OperationCanceledException) { return; }
                catch (Exception e) { trouble = e is WebException ? "I could not reach github.com. Are you online?" : e.Message; }
                if (!stop) try { BeginInvoke((Action)delegate { End(trouble); }); } catch (InvalidOperationException) { }
            }) { IsBackground = true }.Start();
        }

        void End(string trouble)
        {
            yes.Enabled = true;
            bar.Visible = false;
            if (trouble != null) { status.Text = trouble; yes.Text = "Try again"; return; }
            done = true;
            status.Text = "";
            says.Text = "Ready. The engine is running: a small note beside the clock, perhaps behind the little arrow.\r\n\r\nGo back to the radio, paste a YouTube link, and press Use my engine. The first time, your browser asks whether the page may do that. Say yes.\r\n\r\n"
                + "You never have to open this file again. The page starts the engine when it needs it, and the engine ends by itself after three hours without work.";
            yes.Text = "Open the radio";
            no.Text = "Close";
        }
    }

    /// <summary>The small note beside the clock.</summary>
    class Tray : ApplicationContext
    {
        readonly NotifyIcon note = new NotifyIcon();
        readonly System.Windows.Forms.Timer clock = new System.Windows.Forms.Timer { Interval = 60000 };
        readonly Control door = new Control();                              // brings calls from other threads to this one

        public Tray(Server server, Icon icon)
        {
            door.CreateControl();
            IntPtr made = door.Handle;
            note.Icon = new Icon(icon, SystemInformation.SmallIconSize);
            note.Text = "Music2Math engine: running";
            var menu = new ContextMenuStrip();
            var open = menu.Items.Add("Open the radio", null, delegate { Process.Start(Server.Page); });
            open.Font = new Font(open.Font, FontStyle.Bold);
            menu.Items.Add("Stop the engine", null, delegate { Leave(); });
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Remove from this computer\u2026", null, delegate { Process.Start(new ProcessStartInfo(Home.Self, "remove") { UseShellExecute = false }); });
            note.ContextMenuStrip = menu;
            note.DoubleClick += delegate { Process.Start(Server.Page); };
            note.Visible = true;
            server.Stopped += delegate { door.BeginInvoke((Action)Leave); };
            clock.Tick += delegate { if (server.Idle(TimeSpan.FromHours(3))) Leave(); else if (server.Idle(TimeSpan.FromMinutes(3))) ThreadPool.QueueUserWorkItem(delegate { server.Renew(); }); };
            clock.Start();
        }

        void Leave() { clock.Stop(); note.Visible = false; ExitThread(); }
    }

    static class Engine
    {
        static Mutex only;

        /// <summary>One at a time. False if another one is running.</summary>
        static bool Take() { bool mine; only = new Mutex(true, @"Local\Music2Math-engine", out mine); if (!mine) { only.Dispose(); only = null; } return mine; }
        public static void Free() { if (only != null) { only.Dispose(); only = null; } }

        [STAThread]
        static int Main(string[] args)
        {
            ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;     // TLS 1.2, which older Windows does not use by itself
            string what = args.Length > 0 ? args[0] : "";
            if (what == "serve") return Serve(int.Parse(args[1]), args[2]);
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            if (what == "remove") return Remove();
            Icon icon = Icon.ExtractAssociatedIcon(Home.Self);
            using (Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("engine.ico")) if (s != null) icon = new Icon(s);

            if (Server.Who(Server.Port) != null || !Take())                 // it runs already
            {
                if (what != "start") Process.Start(Server.Page);
                return 0;
            }
            var reader = new Reader(Home.Folder);
            if (!Home.Ready || reader.Program == null) { Application.Run(new Setup(reader, icon)); Free(); return 0; }
            var server = new Server(reader, Server.Port);
            if (!server.Open())
            {
                if (what != "start") MessageBox.Show("Another program is using the engine's place (port " + Server.Port + "). Close it and try again.", "Music2Math engine", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return 1;
            }
            if (what != "start") Process.Start(Server.Page);
            Application.Run(new Tray(server, icon));
            server.Close();
            Free();
            return 0;
        }

        /// <summary>For the tests: another port, another yt-dlp, no window and no note.</summary>
        static int Serve(int port, string program)
        {
            var end = new ManualResetEvent(false);
            var server = new Server(new Reader(Path.GetTempPath(), program), port);
            server.Stopped += delegate { end.Set(); };
            if (!server.Open()) return 1;
            end.WaitOne();
            server.Close();
            return 0;
        }

        static int Remove()
        {
            if (MessageBox.Show("Remove the Music2Math engine from this computer?\r\n\r\nThe radio's web page goes on working, only without YouTube links.", "Music2Math engine", MessageBoxButtons.YesNo, MessageBoxIcon.Question) != DialogResult.Yes) return 1;
            for (int i = 0; i < 30 && Server.Who(Server.Port) == "windows"; i++) { Server.AskToStop(Server.Port); Thread.Sleep(200); }
            Thread.Sleep(500);
            Home.Leave();
            MessageBox.Show("The engine is gone from this computer.", "Music2Math engine", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 0;
        }
    }
}
