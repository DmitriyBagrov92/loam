using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The smooth mask of a lawn: a shader shows lawn where about half of it is there, so of all the way from there to gone only a narrow part in the middle is seen. That part has to take its
    /// time. (Eased at one pace all along, the lawn round a bite was gone within three frames, a tenth of a second after the bite.)
    /// </summary>
    public class SoftMaskTests
    {
        private static readonly float[] Uneven = { 8.33f, 16.67f, 8.33f, 8.33f, 25f, 16.67f, 8.33f, 33.3f, 8.33f };

        private static float Smooth(float from, float to, float x)
        {
            var t = Mathf.Clamp01((x - from) / (to - from));
            return t * t * (3f - 2f * t);
        }

        /// <summary>How much of a place is drawn as lawn: "more than half there?", with a smoothstep and some noise, as a ground's shader asks.</summary>
        private static float Lawn(byte mask, float noise) => Smooth(0.35f, 0.6f, Smooth(0.3f, 0.7f, mask / 255f) + noise);

        /// <summary>What a digger does to a lawn of 12 × 12 columns.</summary>
        private static void Do(string what, SoftMask mask)
        {
            for (var z = 0; z < 12; z++)
            for (var x = 0; x < 12; x++)
            {
                var off = new Vector2(x - 5.7f, z - 5.2f).magnitude;
                switch (what)
                {
                    case "a scoop": if (off < 1.8f) mask.Set(x, z, false); break;
                    case "a blast": if (off < 4.5f) mask.Set(x, z, false); break;
                    case "a sprinkle of soil": if (off < 3f) mask.Set(x, z, (byte)(60 + 40 * off)); break;
                    case "it grows back": mask.Set(x, z, true); break;
                }
            }
        }

        [Test]
        public void ALawn_IsSeenToGo([Values("a scoop", "a blast", "a sprinkle of soil", "it grows back")] string what, [Values(0f, 60f, 30f)] float rate)
        {
            var mask = new SoftMask(12, 12, 1);
            if (what == "it grows back")
            {
                Do("a scoop", mask);
                mask.Flush();
                for (var i = 0; i < 100; i++) mask.Ease(0.05f);
            }

            Do(what, mask);
            Assert.IsTrue(mask.Flush());
            var was = (byte[])mask.Pixels.Clone();
            float worst = 0f, change = 0f, now = 0f, arrived = -1f;
            var said = "";
            for (var frame = 0; now < 2f; frame++)
            {
                var dt = rate > 0f ? 1f / rate : Uneven[frame % Uneven.Length] / 1000f;
                now += dt;
                if (!mask.Ease(dt) && arrived < 0f && now > 0.2f) arrived = now;
                for (var i = 0; i < was.Length; i++)
                {
                    if (mask.Pixels[i] == was[i]) continue;
                    for (var noise = -0.15f; noise < 0.16f; noise += 0.15f)
                    {
                        float a = Lawn(was[i], noise), b = Lawn(mask.Pixels[i], noise);
                        change = Mathf.Max(change, Mathf.Abs(b - a));
                        // (From lawn to none in a fifth of a second at the soonest: half as steep again in the middle, and a step of the mask is a whole number.)
                        var leap = Mathf.Abs(b - a) / (dt * 7.5f + 0.06f);
                        if (leap <= worst) continue;
                        worst = leap;
                        said = $"at {now:0.000} s a place went from {a:0.00} lawn to {b:0.00} within {dt * 1000f:0} ms (mask {was[i]} to {mask.Pixels[i]})";
                    }

                    was[i] = mask.Pixels[i];
                }
            }

            Assert.Greater(change, 0.01f, "something was seen to change");
            Assert.LessOrEqual(worst, 1f, said);
            Assert.That(arrived, Is.InRange(0.1f, SoftMask.FadeSeconds + SoftMask.HasteSeconds * 2f + 0.1f), "and then it is there");
        }

        /// <summary>Torn off and put back while it goes: it turns round where it is.</summary>
        [TestCase(0.05f)]
        [TestCase(0.2f)]
        [TestCase(0.4f)]
        public void AChangeUndoneOnTheWay_TurnsRoundFromWhereItIs(float after)
        {
            var mask = new SoftMask(12, 12, 1);
            Do("a scoop", mask);
            mask.Flush();
            for (var t = 0f; t < after; t += 1f / 60f) mask.Ease(1f / 60f);
            var was = (byte[])mask.Pixels.Clone();
            Do("it grows back", mask);
            mask.Flush();
            CollectionAssert.AreEqual(was, mask.Pixels, "nothing has changed yet");
            mask.Ease(1f / 60f);
            for (var i = 0; i < was.Length; i++) Assert.LessOrEqual(Mathf.Abs(Lawn(mask.Pixels[i], 0f) - Lawn(was[i], 0f)), 0.2f);
            for (var t = 0f; t < 1.5f; t += 1f / 60f) mask.Ease(1f / 60f);
            foreach (var p in mask.Pixels) Assert.AreEqual(255, p);
        }
    }
}
