using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using NUnit.Framework;

namespace Loam.Tests
{
    /// <summary>The way of the ground from one shape to the next is worked out twice: in <see cref="TerrainEase"/>, and in LoamEase.hlsl for a host's shaders. Both go the same way.</summary>
    public class EaseShaderTests
    {
        private static readonly string Shader = File.ReadAllText(Path.GetFullPath("Packages/dev.loam.ground/Runtime/Shaders/LoamEase.hlsl"));

        [TestCase("SECONDS", TerrainEase.Seconds)]
        [TestCase("LOOK_SECONDS", TerrainEase.LookSeconds)]
        [TestCase("GONE_SECONDS", TerrainEase.GoneSeconds)]
        [TestCase("CAME_SECONDS", TerrainEase.CameSeconds)]
        public void TheShader_TakesAsLong(string name, float seconds)
        {
            var said = Regex.Match(Shader, $@"#define LOAM_EASE_{name} ([\d.]+)");
            Assert.IsTrue(said.Success, name);
            Assert.AreEqual(seconds, float.Parse(said.Groups[1].Value, CultureInfo.InvariantCulture), 1e-5f);
        }

        /// <summary>How far a face that comes or goes stands back: the shader's own sum, worked out here.</summary>
        [Test]
        public void TheShader_StandsBackAsFar([Values(0f, 0.3f, 0.6f, 0.9f, 1f)] float phase)
        {
            var said = Regex.Match(Shader, @"return phase \* phase \* phase / \(([\d.]+) - phase \* phase\);");
            Assert.IsTrue(said.Success, "LoamEaseStandsBack");
            Assert.AreEqual(TerrainEase.StandsBack(phase), phase * phase * phase / (float.Parse(said.Groups[1].Value, CultureInfo.InvariantCulture) - phase * phase), 1e-3f);
        }

        /// <summary>A mesh without the easing stream reads 0 or 1 for the time it set out at, one that arrived long ago far less: neither is on its way; every real start is.</summary>
        [TestCase(0f, false)]
        [TestCase(1f, false)]
        [TestCase(TerrainEase.LongAgo, false)]
        [TestCase(TerrainEase.ClockOffset, true)]
        public void TheShader_KnowsWhatIsOnItsWay(float since, bool eases)
        {
            var said = Regex.Match(Shader, @"#define LOAM_EASE_CLOCK_FROM ([\d.]+)");
            Assert.IsTrue(said.Success, "LOAM_EASE_CLOCK_FROM");
            Assert.AreEqual(eases, since > float.Parse(said.Groups[1].Value, CultureInfo.InvariantCulture));
        }
    }
}
