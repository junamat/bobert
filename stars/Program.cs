// Star ratings of a beatmap with every combination of mods that changes them,
// calculated by the official osu! rulesets: POST /stars with a .osu file.

using osu.Framework.Audio.Track;
using osu.Framework.Graphics.Textures;
using osu.Game.Beatmaps;
using osu.Game.Beatmaps.Formats;
using osu.Game.IO;
using osu.Game.Rulesets;
using osu.Game.Rulesets.Catch;
using osu.Game.Rulesets.Mania;
using osu.Game.Rulesets.Osu;
using osu.Game.Rulesets.Taiko;
using osu.Game.Skinning;

var rulesets = new Ruleset[] { new OsuRuleset(), new TaikoRuleset(), new CatchRuleset(), new ManiaRuleset() };
var turn = new SemaphoreSlim(1);
var app = WebApplication.CreateSlimBuilder(args).Build();

app.MapGet("/health", () => "ok");
app.MapPost("/stars", async (HttpRequest request, CancellationToken abandoned) =>
{
    using var file = new MemoryStream();
    await request.Body.CopyToAsync(file, abandoned);
    file.Position = 0;
    await turn.WaitAsync(abandoned);
    try
    {
        return Results.Ok(Calculate(file, abandoned));
    }
    catch (Exception error) when (error is not OperationCanceledException)
    {
        return Results.Problem(error.Message, statusCode: 422);
    }
    finally
    {
        turn.Release();
    }
});
app.Run();

StarRatings Calculate(Stream file, CancellationToken abandoned)
{
    using var reader = new LineBufferedReader(file);
    var beatmap = Decoder.GetDecoder<Beatmap>(reader).Decode(reader);
    var ruleset = rulesets.Single(r => r.RulesetInfo.OnlineID == beatmap.BeatmapInfo.Ruleset.OnlineID);
    beatmap.BeatmapInfo.Ruleset = ruleset.RulesetInfo;
    var calculator = ruleset.CreateDifficultyCalculator(new FileBeatmap(beatmap));

    // Hidden and Flashlight only count in osu!, and Easy and Hard Rock not in mania.
    string[] none = [""];
    var difficulty = ruleset is ManiaRuleset ? none : ["", "EZ", "HR"];
    var hidden = ruleset is OsuRuleset ? ["", "HD"] : none;
    var flashlight = ruleset is OsuRuleset ? ["", "FL"] : none;
    var stars = new Dictionary<string, double>();
    foreach (var first in difficulty)
    foreach (var second in hidden)
    foreach (var third in new[] { "", "DT", "HT" })
    foreach (var fourth in flashlight)
    {
        var names = new[] { first, second, third, fourth }.Where(name => name != "").ToArray();
        var mods = names.Select(name => ruleset.CreateModFromAcronym(name)!);
        stars[string.Concat(names)] = calculator.Calculate(mods, abandoned).StarRating;
    }
    return new StarRatings(ruleset.ShortName, stars);
}

record StarRatings(string Ruleset, Dictionary<string, double> Stars);

class FileBeatmap(IBeatmap beatmap) : WorkingBeatmap(beatmap.BeatmapInfo, null)
{
    protected override IBeatmap GetBeatmap() => beatmap;
    public override Texture? GetBackground() => null;
    protected override Track? GetBeatmapTrack() => null;
    protected override ISkin? GetSkin() => null;
    public override Stream? GetStream(string storagePath) => null;
}
