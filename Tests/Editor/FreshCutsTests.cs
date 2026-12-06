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
            cuts.Add(new Vector3(10.2f, 5, 10.1f), 1f, 3f);
            Assert.AreEqual(1, cuts.Count, "the second bite continues the first cut");
            Assert.AreEqual(3f, cuts.Times[0].x, 1e-5f, "…and makes it fresh again");
            Assert.GreaterOrEqual(cuts.Spheres[0].w, 1f);
            Assert.IsTrue(cuts.Dirty);
        }

        [Test]
        public void SeparateCuts_FillTheRing_OldestIsReplaced()
        {
            var cuts = new FreshCuts(1000f);
            for (var i = 0; i < FreshCuts.Capacity + 5; i++) cuts.Add(new Vector3(i * 10f, 0, 0), 1f, i);
            Assert.AreEqual(FreshCuts.Capacity, cuts.Count);
            var oldest = float.MaxValue;
            for (var i = 0; i < cuts.Count; i++) oldest = Mathf.Min(oldest, cuts.Times[i].x);
            Assert.AreEqual(5f, oldest, "the five oldest cuts made room");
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
    }
}
