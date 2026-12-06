using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    public class BlastTests
    {
        // Material 0 soft (1), 1 stone (3), 2 core (6), 3 bedrock (255).
        private static readonly int[] Hardness = { 1, 3, 6, 255 };

        private static VoxelGrid Solid(byte material, int size = 24)
        {
            var g = new VoxelGrid(size, size, size, 0.5f);
            for (var i = 0; i < g.Length; i++)
            {
                g.Density[i] = 255;
                g.Material[i] = material;
            }

            return g;
        }

        private static Vector3 Center => new Vector3(12, 12, 12);

        [Test]
        public void Blast_IgnoresDigPower_ClearsUpToMaxHardness()
        {
            var g = Solid(1);
            var r = VoxelEditor.Blast(g, Center, 4f, 3, Vector3.zero, 0f, Hardness);
            Assert.IsTrue(r.Changed);
            Assert.AreEqual(0, g.Density[g.Index(12, 12, 12)], "center fully cleared");
            Assert.AreEqual(0, g.Density[g.Index(14, 12, 12)], "inner region fully cleared");
            Assert.AreEqual(255, g.Density[g.Index(17, 12, 12)], "outside radius untouched");
        }

        [Test]
        public void Blast_TooHard_IsBlocked()
        {
            var g = Solid(2);
            var r = VoxelEditor.Blast(g, Center, 4f, 5, Vector3.zero, 0f, Hardness);
            Assert.IsFalse(r.Changed);
            Assert.IsTrue(r.Blocked);
            Assert.AreEqual(6, r.BlockingHardness);
        }

        [Test]
        public void Blast_NeverBreaksBedrock()
        {
            var g = Solid(3);
            var r = VoxelEditor.Blast(g, Center, 4f, 99, Vector3.zero, 0f, Hardness);
            Assert.IsFalse(r.Changed);
        }

        [Test]
        public void Blast_Rim_IsSoftenedNotCleared()
        {
            var g = Solid(0);
            VoxelEditor.Blast(g, Center, 4f, 1, Vector3.zero, 0f, Hardness);
            var rim = g.Density[g.Index(12, 12, 16)]; // distance 4 = exactly the radius
            Assert.Greater(rim, 0);
            var nearRim = g.Density[g.Index(12, 12, 15)]; // t = 0.75 → inside the crater (its wall is graded, not a step)
            Assert.Less(nearRim, VoxelGrid.Iso);
            Assert.AreEqual(0, g.Density[g.Index(12, 12, 13)], "well inside it is cleared");
        }

        [Test]
        public void Blast_ShapedCharge_OnlyCarvesAlongDirection()
        {
            var g = Solid(0);
            VoxelEditor.Blast(g, Center, 6f, 1, Vector3.down, 25f, Hardness);
            Assert.AreEqual(0, g.Density[g.Index(12, 8, 12)], "along the cone axis is cleared");
            Assert.AreEqual(255, g.Density[g.Index(12, 16, 12)], "behind the charge untouched");
            Assert.AreEqual(255, g.Density[g.Index(16, 12, 12)], "to the side untouched");
        }

        [Test]
        public void Blast_SparesProtectedBaseCylinder()
        {
            var g = Solid(0);
            VoxelEditor.Blast(g, Center, 4f, 1, Vector3.zero, 0f, Hardness, new Vector2(12, 12), 2f);
            Assert.AreEqual(255, g.Density[g.Index(12, 12, 12)], "inside protected cylinder");
            Assert.Less(g.Density[g.Index(15, 12, 12)], VoxelGrid.Iso, "outside it is blasted");
        }
    }
}
