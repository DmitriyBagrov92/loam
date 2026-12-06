using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// What the lasers bore and what a blast leaves must be round, not built of 0.5 m blocks. Both used to empty every
    /// cell inside their radius and leave the ones outside untouched — a staircase of cubes for the mesher to draw.
    /// </summary>
    public class SmoothCutTests
    {
        private const int Size = 32;
        private const float Vs = 0.5f;
        private static readonly int[] Hardness = { 1 };
        private const float RmsLimit = 0.2f, WorstLimit = 0.45f;

        /// <summary>Full ground up to y = 20, graded like the generator's (64 per voxel) at its surface.</summary>
        private static VoxelGrid Ground()
        {
            var g = new VoxelGrid(Size, Size, Size, Vs);
            for (var y = 0; y < Size; y++)
            for (var z = 0; z < Size; z++)
            for (var x = 0; x < Size; x++)
                g.Density[g.Index(x, y, z)] = (byte)Mathf.Clamp(Mathf.RoundToInt(127.5f + (20f - y) * 64f), 0, 255);
            return g;
        }

        private static float Fold(VoxelGrid g, Vector3 min, Vector3 max, out Vector3 where) =>
            MeshMetrics.MaxFold(MeshMetrics.Build(g, Size - 1), Vs, min, max, out where);

        /// <summary>A laser held on one spot until it stops cutting: a round pocket 1.8 voxels in radius, well under the surface.</summary>
        [TestCase(0f, 0f, 0f)]
        [TestCase(0.5f, 0.25f, 0f)]
        [TestCase(0.3f, 0.5f, 0.4f)]
        public void ALaserBore_IsRound_WhereverItsCentreFallsBetweenTheCells(float ox, float oy, float oz)
        {
            using var g = Ground();
            var centre = new Vector3(16f + ox, 12f + oy, 16f + oz);
            for (var k = 0; k < 40; k++) VoxelEditor.DigSphere(g, centre, 1.8f, 210f, 5, Hardness);
            // Every vertex of the pocket's wall lies on the sphere (the pocket is 8 voxels under the surface: nothing else is near).
            var mesh = MeshMetrics.Build(g, Size - 1);
            float worst = 0f, sum = 0f;
            var n = 0;
            foreach (var v in mesh.Vertices)
            {
                var d = (v / Vs - centre).magnitude;
                if (d > 3.5f) continue;
                var off = Mathf.Abs(d - 1.8f);
                worst = Mathf.Max(worst, off);
                sum += off * off;
                n++;
            }

            Assert.Greater(n, 20, "the pocket has a wall");
            var rms = Mathf.Sqrt(sum / n);
            Debug.Log($"[cut] bore offset ({ox},{oy},{oz}): rms {rms:0.000}, worst {worst:0.000} voxels off the sphere ({n} vertices)");
            Assert.Less(rms, RmsLimit, $"the wall lies on the sphere (rms {rms:0.00}, worst {worst:0.00} voxels off it)");
            Assert.Less(worst, WorstLimit, $"no vertex stands off it (worst {worst:0.00} voxels)");
            // …and it is the size it should be: its wall stands 1.8 voxels from the centre along every axis.
            foreach (var axis in new[] { Vector3.right, Vector3.up, Vector3.forward })
            {
                var edge = 0f;
                for (var d = 0f; d < 4f; d += 0.05f)
                {
                    var p = centre + axis * d;
                    if (Sample(g, p) >= 127.5f)
                    {
                        edge = d;
                        break;
                    }
                }

                Assert.AreEqual(1.8f, edge, 0.3f, $"the wall along {axis}");
            }
        }

        [TestCase(3.5f)]
        [TestCase(4f)]
        [TestCase(4.5f)]
        [TestCase(5f)]
        [TestCase(5.5f)]
        public void ABlastCrater_IsABowl_NotAStaircase(float radius)
        {
            using var g = Ground();
            var centre = new Vector3(16f, 20f, 16f);
            var r = VoxelEditor.Blast(g, centre, radius, 5, Vector3.zero, 0f, Hardness, default, 0f);
            Assert.Greater(r.Removed, 255 * 10, "a crater was blown");
            var fold = Fold(g, new Vector3(6f, 8f, 6f), new Vector3(26f, 18.6f, 26f), out var where);
            Debug.Log($"[cut] crater r {radius}: sharpest fold {fold:0.0}");
            Assert.Less(fold, 52f, $"the crater's sharpest fold (below its rim) is {fold:0}° at {where}");
        }

        private static float Sample(VoxelGrid g, Vector3 p)
        {
            int x = Mathf.FloorToInt(p.x), y = Mathf.FloorToInt(p.y), z = Mathf.FloorToInt(p.z);
            float fx = p.x - x, fy = p.y - y, fz = p.z - z;
            float D(int dx, int dy, int dz) => g.Density[g.Index(x + dx, y + dy, z + dz)];
            return Mathf.Lerp(
                Mathf.Lerp(Mathf.Lerp(D(0, 0, 0), D(1, 0, 0), fx), Mathf.Lerp(D(0, 1, 0), D(1, 1, 0), fx), fy),
                Mathf.Lerp(Mathf.Lerp(D(0, 0, 1), D(1, 0, 1), fx), Mathf.Lerp(D(0, 1, 1), D(1, 1, 1), fx), fy), fz);
        }
    }
}
