using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>The lawn under poured ground goes by degrees; where its own ground is dug or broken up it is gone.</summary>
    public class TurfCoverTests
    {
        private const float Surface = 8.3f; // voxels: the top cell (y = 8) is part filled
        private VoxelGrid _g;
        private readonly bool[] _granular = { true };

        [SetUp]
        public void SetUp()
        {
            _g = new VoxelGrid(6, 16, 6, 0.5f);
            for (var z = 0; z < 6; z++)
            for (var x = 0; x < 6; x++)
            {
                _g.Surface[z * 6 + x] = Surface;
                for (var y = 0; y < 16; y++) _g.Density[_g.Index(x, y, z)] = VoxelGrid.SurfaceDensity(Surface, y);
            }
        }

        [TearDown]
        public void TearDown() => _g.Dispose();

        private void Pour(int units) => Assert.AreEqual(0, VoxelEditor.Deposit(_g, _granular, _g.Index(3, 8, 3), 0, units, null));

        [Test]
        public void UntouchedLawn_IsWhole()
        {
            Assert.AreEqual(255, TurfCover.Intact(_g, 3, 3));
        }

        [TestCase(8, 0.83f)] // one clod's worth
        [TestCase(16, 0.67f)]
        [TestCase(24, 0.5f)]
        [TestCase(40, 0.17f)]
        public void GroundPouredOnTheLawn_HidesItByDegrees(int units, float left)
        {
            Pour(units);
            Assert.AreEqual(left, TurfCover.Intact(_g, 3, 3) / 255f, 0.02f, $"{units} units poured");
            Assert.AreEqual(255, TurfCover.Intact(_g, 2, 3), "the column next to it is untouched");
        }

        [TestCase(48)]
        [TestCase(120)]
        [TestCase(600)]
        public void EnoughGroundPouredOnTheLawn_HidesItAltogether(int units)
        {
            Pour(units);
            Assert.AreEqual(0, TurfCover.Intact(_g, 3, 3));
        }

        [Test]
        public void MoreGround_NeverShowsMoreLawn()
        {
            var last = 255;
            for (var k = 0; k < 20; k++)
            {
                Pour(4);
                var now = TurfCover.Intact(_g, 3, 3);
                Assert.LessOrEqual(now, last, $"after {4 * (k + 1)} units");
                last = now;
            }

            Assert.AreEqual(0, last);
        }

        [TestCase(7, 60)] // a scoop out of the cell under the surface
        [TestCase(8, 30)] // the top skimmed off
        [TestCase(6, 255)] // dug from below
        public void LawnWhoseGroundWasTaken_IsGone(int y, int taken)
        {
            var i = _g.Index(3, y, 3);
            if (y == 6) _g.Density[_g.Index(3, 7, 3)] = 0; // (a hole reaching up to the surface cells)
            _g.Density[i] = (byte)Mathf.Max(0, _g.Density[i] - taken);
            if (_g.Density[_g.Index(3, 7, 3)] == VoxelGrid.SurfaceDensity(Surface, 7) && _g.Density[_g.Index(3, 8, 3)] == VoxelGrid.SurfaceDensity(Surface, 8))
                Assert.Fail("(the setup) nothing was taken at the surface: the case tests nothing");
            Assert.AreEqual(0, TurfCover.Intact(_g, 3, 3));
        }

        [Test]
        public void LawnBrokenUpWhereItLay_IsGone()
        {
            _g.Loose[_g.Index(3, 7, 3)] = 1; // its own ground went loose (a slide passed through), nothing added
            Assert.AreEqual(0, TurfCover.Intact(_g, 3, 3));
        }
    }
}
