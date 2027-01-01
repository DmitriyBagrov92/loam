using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    public class FreshCutsTests
    {
        [Test]
        public void RepeatedBitesInOnePlace_RefreshOneEntry()
        {
            var cuts = new FreshCuts(100f);
            cuts.Add(new Vector3(10, 5, 10), 1f, 0f);
            cuts.Expire(2f);
            cuts.Add(new Vector3(10.2f, 5, 10.1f), 1f, 3f);
            cuts.Expire(3f + FreshCuts.Soaking);
            Assert.AreEqual(1, cuts.Count, "the second bite continues the first cut");
            Assert.AreEqual(3f, cuts.Times[0].x, 1e-5f, "…and makes it fresh again");
            Assert.AreEqual(1f, cuts.Times[0].y, 1e-5f, "all of it");
            Assert.GreaterOrEqual(cuts.Spheres[0].w, 1f);
            Assert.IsTrue(cuts.Dirty);
        }

        [Test]
        public void SeparateCuts_FillThePlaces_TheOldestMakeRoom()
        {
            var cuts = new FreshCuts(1000f);
            for (var i = 0; i < FreshCuts.Kept + 5; i++)
            {
                cuts.Add(new Vector3(i * 10f, 0, 0), 1f, i);
                cuts.Expire(i + 0.9f);
            }

            Assert.AreEqual(FreshCuts.Kept, cuts.Count);
            var oldest = float.MaxValue;
            for (var i = 0; i < cuts.Count; i++) oldest = Mathf.Min(oldest, cuts.Times[i].x);
            Assert.AreEqual(5f, oldest, "the five oldest cuts made room");
        }

        /// <summary>A host that cuts in many places within one frame: there is a place for each, and never more than there are.</summary>
        [Test]
        public void ManyCutsWithinOneFrame_AllGetAPlace()
        {
            var cuts = new FreshCuts(1000f);
            for (var i = 0; i < FreshCuts.Kept; i++) cuts.Add(new Vector3(i * 10f, 0, 0), 1f, 0f);
            for (var i = 0; i < 20; i++) cuts.Add(new Vector3(i * 10f, 0, 50f), 1f, 2f);
            Assert.LessOrEqual(cuts.Count, FreshCuts.Capacity);
            const float later = 2.01f + FreshCuts.Soaking;
            cuts.Expire(later);
            Assert.AreEqual(FreshCuts.Kept, cuts.Count);
            for (var i = 0; i < 20; i++) Assert.Greater(Wet(cuts, new Vector3(i * 10f, 0, 50f), later, 600f), 0.99f, $"new cut {i}");
        }

        [Test]
        public void CutsDryOut_AndAreDropped()
        {
            var cuts = new FreshCuts(90f);
            cuts.Add(Vector3.zero, 1f, 0f);
            cuts.Add(new Vector3(50, 0, 0), 1f, 60f);
            cuts.ClearDirty();
            cuts.Expire(100f);
            Assert.AreEqual(1, cuts.Count, "the first cut is dry after 90 s");
            Assert.AreEqual(50f, cuts.Spheres[0].x, 1e-5f);
            Assert.IsTrue(cuts.Dirty, "the shader globals need an update");
        }

        [Test]
        public void OnceNothingChanges_TheShaderIsNotToldAgain()
        {
            var cuts = new FreshCuts(90f);
            cuts.Add(Vector3.zero, 1f, 0f);
            for (var t = 0f; t < FreshCuts.Soaking + 0.05f; t += 0.01f) cuts.Expire(t);
            cuts.ClearDirty();
            for (var t = 1f; t < 2f; t += 0.1f) cuts.Expire(t);
            Assert.IsFalse(cuts.Dirty);
        }

        // ------------------------------------------------------------------ nothing of it leaps

        private static readonly float[] Uneven = { 8.33f, 16.67f, 8.33f, 8.33f, 25f, 16.67f, 8.33f, 33.3f, 8.33f };

        private static float Smooth(float from, float to, float x)
        {
            var t = Mathf.Clamp01((x - from) / (to - from));
            return t * t * (3f - 2f * t);
        }

        /// <summary>How wet a place is, as a ground's shader works it out of the cuts.</summary>
        private static float Wet(FreshCuts cuts, Vector3 at, float now, float dry)
        {
            var wet = 0f;
            for (var i = 0; i < cuts.Count; i++)
            {
                Vector4 cut = cuts.Spheres[i], times = cuts.Times[i];
                var d = Vector3.Distance(at, cut) / cut.w;
                if (d >= 1.35f) continue;
                var fresh = Mathf.Clamp01(1f - (now - times.x) / (dry * (1f - 0.55f * Smooth(0.4f, 1.35f, d))));
                wet = Mathf.Max(wet, fresh * fresh * (1f - Smooth(0.95f, 1.35f, d)) * times.y);
            }

            return wet;
        }

        /// <summary>
        /// The walls of a pit get wet where they are cut, and dry again; from one frame to the next no place of them does more of that than it can in a frame. (A whole wall
        /// went dark in the very frame of each bite, and light again in that in which its cut made room for a new one.)
        /// </summary>
        [Test]
        public void NothingOfTheWet_LeapsFromOneFrameToTheNext(
            [Values("a new cut", "one half dry is dug at again", "one more than there is room for", "bite after bite")] string what, [Values(0f, 60f, 30f)] float rate)
        {
            const float dry = 8f;
            var cuts = new FreshCuts(dry * 1.2f);
            var bites = new System.Collections.Generic.List<(float when, Vector3 at)>();
            var random = new System.Random(5);
            Vector3 Near(float spread) => new Vector3((float)random.NextDouble() - 0.5f, (float)random.NextDouble() * 0.3f, (float)random.NextDouble() - 0.5f) * spread;
            switch (what)
            {
                case "a new cut":
                    bites.Add((0.1f, Vector3.zero));
                    break;
                case "one half dry is dug at again":
                    bites.Add((0f, Vector3.zero));
                    bites.Add((3f, new Vector3(0.45f, 0f, 0.1f)));
                    break;
                case "one more than there is room for":
                    for (var i = 0; i < FreshCuts.Kept; i++) bites.Add((i * 0.01f, new Vector3(i * 4f, 0f, 0f)));
                    bites.Add((1f, new Vector3(0f, 0f, 9f)));
                    bites.Add((1.1f, new Vector3(4f, 0f, 9f)));
                    break;
                default:
                    for (var i = 0; i < 60; i++) bites.Add((0.05f + i * 0.09f, Near(4f)));
                    break;
            }

            var places = new System.Collections.Generic.List<Vector3>();
            for (var z = -8; z <= 8; z++)
            for (var x = -8; x <= 8; x++)
                places.Add(new Vector3(x, 0f, z) * 0.3f);
            if (what == "one more than there is room for")
                for (var i = 0; i < 8; i++) places.Add(new Vector3(i * 1.1f, 0f, i % 2 * 9f));
            var was = new float[places.Count];
            float worst = 0f, wettest = 0f, now = 0f, end = bites[bites.Count - 1].when + 1f;
            var said = "";
            for (int frame = 0, next = 0; now < end; frame++)
            {
                var dt = rate > 0f ? 1f / rate : Uneven[frame % Uneven.Length] / 1000f;
                now += dt;
                for (; next < bites.Count && bites[next].when <= now; next++) cuts.Add(bites[next].at, 0.8f, now);
                cuts.Expire(now);
                for (var k = 0; k < places.Count; k++)
                {
                    var wet = Wet(cuts, places[k], now, dry);
                    // (A smooth way there in Soaking seconds is half as steep again in its middle; a cut that grows as it soaks comes to twice that at its edge.)
                    var leap = Mathf.Abs(wet - was[k]) / (3f * dt / FreshCuts.Soaking);
                    if (leap > worst)
                    {
                        worst = leap;
                        said = $"at {now:0.000} s the place {places[k]} went from {was[k]:0.00} to {wet:0.00} within {dt * 1000f:0} ms";
                    }

                    was[k] = wet;
                    wettest = Mathf.Max(wettest, wet);
                }
            }

            Assert.Greater(wettest, 0.9f, "it does get wet");
            Assert.LessOrEqual(worst, 1f, said);
        }
    }
}
