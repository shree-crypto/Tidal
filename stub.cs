using System;
class P { static int Main(string[] a) {
  Console.Error.WriteLine("stub progress on stderr: " + string.Join(" ", a));
  if (a[0] == "pack") { string o = a[Array.IndexOf(a, "--out") + 1]; System.IO.Directory.CreateDirectory(o); System.IO.File.WriteAllText(o + "\\tidal.json", "{}"); }
  if (a[0] == "bench" || a[0] == "ppl") Console.WriteLine("{\"decode_tok_s\":1.5,\"ssd_mb_per_token\":2.0,\"cand_refined_pct\":50}");
  if (a[0] == "devices") Console.WriteLine("stub gpu");
  return Array.IndexOf(new[]{"pack","bench","ppl","devices","--version","tasks"}, a[0]) < 0 ? 1 : 0; } }
