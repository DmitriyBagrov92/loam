using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The support spray's crust (0.3.3): a crust with ground behind it holds — a glued wall, a pit's rim, a tunnel's roof,
    /// a block's corner, a flat coat; a crust standing free — a sheet one cell thick, a ribbon, a post, a shelf — cracks off
    /// at the first look, loose, and comes down with the soil.
    /// </summary>
    public class BoundCrustTests
    {
        private const byte Soil = 0, Rock = 1;
        private GroundPalette _palette;
        private VoxelGrid _g;
        private SoilSimulation _sim;
        private IslandFinder _finder;

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, ReposeAngle = 45f },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(24, 24, 24, 0.5f);
            _sim = new SoilSimulation(_g, _palette);
            _finder = new IslandFinder(_g, _palette);
            for (var y = 0; y <= 2; y++) Fill(0, 23, y, y, 0, 23, Rock); // a rock floor
        }

        [TearDown]
        public void TearDown()
        {
            _finder.Dispose();
            _sim.Dispose();
            _g.Dispose();
        }

        private void Fill(int x0, int x1, int y0, int y1, int z0, int z1, byte material, bool bound = false)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 255;
                _g.Material[i] = material;
                _g.Loose[i] = bound ? GroundFlags.Stable : (byte)0;
            }
        }

        private void Clear(int x0, int x1, int y0, int y1, int z0, int z1)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = 0;
                _g.Loose[i] = 0;
            }
        }

        private int Bound(int x0, int x1, int y0, int y1, int z0, int z1)
        {
            var n = 0;
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
                if (GroundFlags.IsStable(_g.Loose[_g.Index(x, y, z)]) && _g.Density[_g.Index(x, y, z)] >= VoxelGrid.Iso) n++;
            return n;
        }

        private void Look() => _finder.Find(new Vector3Int(1, 1, 1), new Vector3Int(22, 22, 22));

        /// <summary>Looks, lets the soil move what cracked, looks again — as the host does when the soil moves.</summary>
        private string Crumble(int rounds)
        {
            var log = "";
            for (var r = 0; r < rounds; r++)
            {
                Look();
                log += $"[{_finder.Cracked.Length} cracked, {Bound(0, 23, 3, 23, 0, 23)} bound, ";
                _sim.ActivateRegion(Vector3Int.zero, new Vector3Int(23, 23, 23));
                for (var t = 0f; t < 1.5f; t += 0.05f) _sim.Step(r * 2f + t);
                log += $"{_sim.ActiveCount} active] ";
            }

            return log;
        }

        // ------------------------------------------------------------------ holds

        [Test]
        public void ACrustOnASoilWall_Holds()
        {
            Fill(4, 19, 3, 12, 12, 19, Soil); // a bank of soil, its face at z = 12
            Fill(4, 19, 3, 12, 12, 12, Soil, bound: true); // glued face
            Look();
            Assert.AreEqual(0, _finder.Cracked.Length);
            Assert.AreEqual(16 * 10, Bound(4, 19, 3, 12, 12, 12));
        }

        [Test]
        public void AFlatCoat_ACornerOfAGluedBlock_AndATwoCellWall_Hold()
        {
            Fill(3, 8, 3, 3, 3, 8, Soil, bound: true); // a coat on the rock floor
            Fill(12, 16, 3, 7, 12, 16, Soil, bound: true); // a glued block (its corners are corners)
            Fill(3, 4, 3, 9, 14, 20, Soil, bound: true); // a wall two cells thick
            Look();
            Assert.AreEqual(0, _finder.Cracked.Length, "every cell has ground behind it");
        }

        [Test]
        public void AGluedTunnelRoof_Holds()
        {
            Fill(2, 21, 3, 12, 2, 21, Soil);
            Clear(8, 14, 4, 7, 2, 21); // a tunnel along z
            Fill(8, 14, 8, 8, 2, 21, Soil, bound: true); // its roof glued
            Look();
            Assert.AreEqual(0, _finder.Cracked.Length);
        }

        // ------------------------------------------------------------------ cracks

        [Test]
        public void AOneCellSheet_LeftStandingWhenTheGroundBehindIsGone_CracksAway()
        {
            Fill(4, 19, 3, 12, 12, 19, Soil);
            Fill(4, 19, 3, 12, 12, 12, Soil, bound: true);
            Clear(4, 19, 3, 12, 13, 19); // everything behind the glued face dug out: a free sheet
            Look();
            Assert.AreEqual(0, Bound(4, 19, 4, 12, 12, 12), "all of it at the first look (its foot on the rock floor is a strip on the ground)");
            var log = Crumble(8);
            Assert.AreEqual(0, Bound(0, 23, 4, 23, 0, 23), "none of it stands: " + log);
        }

        [Test]
        public void ARibbonHangingFromARim_CracksAway([Values(0, 1)] int diagonal)
        {
            Fill(2, 21, 3, 3, 2, 21, Soil); // a floor of soil
            Fill(2, 21, 12, 14, 2, 8, Soil); // a rim above (held by nothing glued; it is the ribbon's top)
            for (var y = 4; y <= 12; y++)
            {
                var x = 10 + (diagonal == 1 ? (y - 4) / 2 : 0);
                var z = 9 + (diagonal == 1 ? (y - 3) / 2 : 0);
                Fill(x, x, y, y, z, z + 1, Soil, bound: true); // a ribbon two cells wide, one thick, from the rim down
            }

            var log = Crumble(10);
            Assert.AreEqual(0, Bound(0, 23, 5, 11, 0, 23), "the ribbon is gone (its foot lying on the floor may stay): " + log);
        }

        [Test]
        public void APost_CracksAway()
        {
            Fill(5, 5, 3, 10, 5, 5, Soil, bound: true); // a post
            Fill(9, 10, 3, 10, 9, 9, Soil, bound: true); // a post two cells wide, one thick
            var log = Crumble(10);
            Assert.AreEqual(0, Bound(5, 5, 4, 10, 5, 5), "the post: " + log);
            Assert.AreEqual(0, Bound(9, 10, 4, 10, 9, 9), "the flat post: " + log);
        }

        [Test]
        public void AGluedPlate_OverAGap_Holds()
        {
            Fill(2, 21, 3, 10, 2, 21, Soil);
            Clear(8, 14, 3, 9, 8, 14); // a cavity under the surface
            Fill(6, 16, 10, 10, 6, 16, Soil, bound: true); // the roof over it sprayed: one cell thick, air above and below
            Look();
            Assert.AreEqual(0, _finder.Cracked.Length, "a plate held round its edges is not a crust standing free");
        }
    }
}
