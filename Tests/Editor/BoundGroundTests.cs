using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;
using Loam;

namespace Loam.Tests
{
    /// <summary>
    /// The support spray binds ground (<see cref="GroundFlags.Stable"/>): bound ground neither falls nor slides and
    /// carries what lies on it — a ceiling over a gallery, a steep bank, a heap. It digs like any ground, and a bound
    /// lump cut off from everything is found as an island (it falls).
    /// </summary>
    public class BoundGroundTests
    {
        private const byte Soil = 0, Rock = 1;
        private const int Size = 24;
        private VoxelGrid _g;
        private GroundPalette _palette;
        private SoilSimulation _sim;

        [SetUp]
        public void SetUp()
        {
            _palette = new GroundPalette(new[]
            {
                new GroundMaterial { Name = "Soil", Hardness = 1, Color = Color.yellow, Granular = true, ReposeAngle = 34f, CohesionHeight = 0 },
                new GroundMaterial { Name = "Rock", Hardness = 3, Color = Color.gray, Granular = false, ReposeAngle = 38f, CohesionHeight = 0 },
                GroundMaterial.Bedrock(Color.black),
            });
            _g = new VoxelGrid(Size, Size, Size, 0.5f);
            _sim = new SoilSimulation(_g, _palette);
            Fill(0, Size - 1, 0, 2, 0, Size - 1, Rock); // a rock floor
        }

        [TearDown]
        public void TearDown()
        {
            _sim.Dispose();
            _g.Dispose();
        }

        private void Fill(int x0, int x1, int y0, int y1, int z0, int z1, byte material, byte density = 255)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                _g.Density[i] = density;
                _g.Material[i] = material;
                if (density == 0) _g.Loose[i] = 0;
            }
        }

        private void Spray(int x0, int x1, int y0, int y1, int z0, int z1)
        {
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
            {
                var i = _g.Index(x, y, z);
                if (_g.Density[i] > 0) _g.Loose[i] |= GroundFlags.Stable;
            }
        }

        private void Run(float seconds)
        {
            _sim.ActivateRegion(Vector3Int.zero, new Vector3Int(Size - 1, Size - 1, Size - 1));
            for (var t = 0f; t < seconds; t += 0.05f) _sim.Step(t);
        }

        private int Solid(int x0, int x1, int y0, int y1, int z0, int z1)
        {
            var n = 0;
            for (var y = y0; y <= y1; y++)
            for (var z = z0; z <= z1; z++)
            for (var x = x0; x <= x1; x++)
                if (_g.Density[_g.Index(x, y, z)] >= VoxelGrid.Iso) n++;
            return n;
        }

        /// <summary>Soil 5 m deep with a gallery dug through it (2 m wide, 1.5 m high), a 1 m roof of soil over the gallery.</summary>
        private void Gallery()
        {
            Fill(4, 19, 3, 12, 4, 19, Soil);
            Fill(9, 12, 3, 5, 4, 19, Soil, 0);
        }

        [Test]
        public void ARoofOfSoil_FallsIntoTheGallery_UnlessItIsSprayed()
        {
            Gallery();
            var roof = Solid(9, 12, 6, 7, 6, 17);
            Run(20f);
            // Untreated, the roof comes down: what stood over the gallery falls into it and the ground over it sinks. (The
            // ground falling after it settles at its angle over the gallery — where the roof was is ground again.)
            Assert.Greater(Solid(9, 12, 3, 5, 6, 17), 4 * 3 * 12 * 3 / 4, "untreated, the roof comes down into the gallery and fills it");
            Assert.Less(Solid(9, 12, 12, 12, 6, 17), 4 * 12 / 4, "and the ground over it sinks");

            Fill(0, Size - 1, 3, Size - 1, 0, Size - 1, Soil, 0);
            Gallery();
            Spray(7, 14, 3, 8, 4, 19); // the roof and both walls, as one sprays a tunnel
            Run(20f);
            Assert.AreEqual(roof, Solid(9, 12, 6, 7, 6, 17), "sprayed, the roof holds");
            // (Away from its mouths: unsprayed soil above them slides down and a little way in.)
            Assert.AreEqual(0, Solid(9, 12, 3, 5, 8, 15), "and the gallery stays open");
            Assert.AreEqual(0, _sim.ActiveCount, "nothing is left moving");
        }

        [Test]
        public void ASheerBank_Slumps_UnlessItIsSprayed()
        {
            Fill(4, 11, 3, 12, 4, 19, Soil); // a block of soil with a vertical face 5 m high at x = 11
            Run(30f);
            Assert.Greater(Solid(12, 16, 3, 4, 6, 17), 20, "untreated, the face slumps out over the floor");

            Fill(0, Size - 1, 3, Size - 1, 0, Size - 1, Soil, 0);
            Fill(4, 11, 3, 12, 4, 19, Soil);
            Spray(10, 11, 3, 12, 4, 19); // the face, two cells deep
            Spray(4, 11, 11, 12, 4, 19); // and the top
            Spray(4, 11, 3, 12, 4, 5);   // and the ends
            Spray(4, 11, 3, 12, 18, 19);
            Spray(4, 5, 3, 12, 4, 19);
            Run(30f);
            Assert.AreEqual(0, Solid(12, 16, 3, 12, 4, 19), "sprayed, nothing leaves the face");
            Assert.AreEqual(8 * 10 * 16, Solid(4, 11, 3, 12, 4, 19), "the block stands as it was");
        }

        [Test]
        public void APouredHeap_Spreads_UnlessItIsSprayed()
        {
            void Tower()
            {
                Fill(10, 13, 3, 12, 10, 13, Soil);
                for (var y = 3; y <= 12; y++)
                for (var z = 10; z <= 13; z++)
                for (var x = 10; x <= 13; x++)
                    _g.Loose[_g.Index(x, y, z)] = GroundFlags.Loose;
            }

            Tower();
            Run(30f);
            Assert.Less(Solid(10, 13, 9, 12, 10, 13), 8, "untreated loose ground runs out to its angle of repose");

            Fill(0, Size - 1, 3, Size - 1, 0, Size - 1, Soil, 0);
            Tower();
            Spray(10, 13, 3, 12, 10, 13);
            Run(30f);
            Assert.AreEqual(4 * 4 * 10, Solid(10, 13, 3, 12, 10, 13), "sprayed, it stands");
            Assert.IsTrue(GroundFlags.IsLoose(_g.Loose[_g.Index(11, 8, 11)]), "it is still loose ground underneath the spray (easy to dig)");
        }

        [Test]
        public void SoilPouredOntoBoundGround_PilesUpOnIt_AndRunsOffIt()
        {
            Fill(4, 19, 3, 6, 4, 19, Soil);
            Spray(4, 19, 3, 6, 4, 19);
            var touched = new List<int>();
            for (var k = 0; k < 40; k++) VoxelEditor.Deposit(_g, _palette.Granular, _g.Index(11, 7, 11), Soil, 255, touched);
            Run(30f);
            Assert.AreEqual(16 * 4 * 16, Solid(4, 19, 3, 6, 4, 19), "the bound ground is untouched");
            Assert.Greater(Solid(6, 17, 7, 9, 6, 17), 12, "the poured soil lies on it");
            Assert.Less(Solid(11, 11, 10, 20, 11, 11), 2, "as a heap, not a column");
        }

        [Test]
        public void Digging_TakesTheSprayWithTheGround()
        {
            Fill(4, 19, 3, 12, 4, 19, Soil);
            Spray(4, 19, 3, 12, 4, 19);
            var hardness = new[] { 1, 3 };
            VoxelEditor.DigSphere(_g, new Vector3(11, 12, 11), 2.2f, 400f, 5, hardness);
            VoxelEditor.DigSphere(_g, new Vector3(11, 12, 11), 2.2f, 400f, 5, hardness);
            VoxelEditor.Blast(_g, new Vector3(16, 12, 16), 2.5f, 5, Vector3.zero, 0f, hardness, default, 0f);
            var removed = new int[2];
            for (var k = 0; k < 6; k++) VoxelEditor.Scoop(_g, new Vector3(6, 12.2f, 6), Vector3.down, 1.3f, 1.1f, 600, 5, hardness, removed);
            var emptied = 0;
            for (var i = 0; i < _g.Length; i++)
            {
                if (_g.Density[i] != 0) continue;
                emptied++;
                Assert.AreEqual(0, _g.Loose[i], "an emptied cell keeps no flag");
            }

            Assert.Greater(emptied - (Size * Size * Size - 16 * 10 * 16 - Size * Size * 3), 8, "the laser, the blast and the scoop all removed bound ground");
        }

        [Test]
        public void SetStable_BindsOnlyGround_AndFreesItAgain()
        {
            Fill(4, 19, 3, 8, 4, 19, Soil);
            var touched = new List<int>();
            var bound = VoxelEditor.SetStable(_g, new Vector3(11, 8, 11), 2.5f, true, touched);
            Assert.Greater(bound, 20);
            Assert.AreEqual(bound, touched.Count);
            foreach (var i in touched) Assert.Greater(_g.Density[i], 0, "only cells that hold ground are bound");
            Assert.AreEqual(0, VoxelEditor.SetStable(_g, new Vector3(11, 8, 11), 2.5f, true, null), "nothing left to bind there");
            Assert.AreEqual(bound, VoxelEditor.SetStable(_g, new Vector3(11, 8, 11), 3.5f, false, null), "and all of it can be freed");
            for (var i = 0; i < _g.Length; i++) Assert.IsFalse(GroundFlags.IsStable(_g.Loose[i]));
            Assert.AreEqual(0, VoxelEditor.SetStable(_g, new Vector3(1, 8, 11), 1.5f, true, null), "the field's edge strip is never bound");
        }

        [TestCase("hanging under a roof")]
        [TestCase("standing on soil")]
        [TestCase("stuck to a wall")]
        public void BoundGround_IsAnIsland_OnlyWhenNothingCarriesIt(string scene)
        {
            using var finder = new IslandFinder(_g, _palette);
            Fill(10, 12, 9, 11, 10, 12, Soil);
            Spray(10, 12, 9, 11, 10, 12);
            if (scene == "hanging under a roof") Fill(4, 19, 12, 14, 4, 19, Soil);
            if (scene == "standing on soil") Fill(4, 19, 3, 8, 4, 19, Soil);
            if (scene == "stuck to a wall") Fill(13, 19, 3, 14, 4, 19, Soil);
            var islands = finder.Find(new Vector3Int(9, 8, 9), new Vector3Int(13, 12, 13));
            if (scene == "hanging under a roof") Assert.AreEqual(1, islands, "soil on top of it only weighs on it: it falls");
            else Assert.AreEqual(0, islands, $"{scene}: it is carried");
        }

        // ------------------------------------------------------------------ bound ground never hangs in the air

        private int Islands(Vector3Int editMin, Vector3Int editMax)
        {
            using var finder = new IslandFinder(_g, _palette);
            return finder.Find(editMin, editMax);
        }

        /// <summary>A bound cap on a pillar of soil: it stands while the pillar does, whatever is dug around it.</summary>
        [Test]
        public void ABoundCap_StandsOnItsPillar_AndIsAnIslandOnceThePillarIsGone()
        {
            Fill(10, 13, 3, 9, 10, 13, Soil);    // the pillar
            Fill(9, 14, 10, 11, 9, 14, Soil);    // the cap, wider than the pillar
            Spray(9, 14, 10, 11, 9, 14);
            Assert.AreEqual(0, Islands(new Vector3Int(9, 9, 9), new Vector3Int(14, 11, 14)), "the pillar carries the cap");
            Fill(10, 13, 6, 9, 10, 13, Soil, 0); // the top of the pillar dug away from under the cap
            Assert.AreEqual(1, Islands(new Vector3Int(10, 6, 10), new Vector3Int(13, 9, 13)), "nothing under or beside the cap: it comes down");
        }

        /// <summary>A bound roof over a gallery holds on one wall; with the last wall gone it is an island.</summary>
        [Test]
        public void ABoundRoof_HoldsOnOneWall_AndIsAnIslandWithNone()
        {
            Fill(6, 7, 3, 8, 8, 15, Soil);       // one wall
            Fill(6, 15, 9, 10, 8, 15, Soil);     // the roof, reaching 4 m out from it
            Spray(6, 15, 9, 10, 8, 15);
            Assert.AreEqual(0, Islands(new Vector3Int(8, 3, 8), new Vector3Int(15, 8, 15)), "one wall is support enough");
            Fill(6, 7, 3, 8, 8, 15, Soil, 0);
            Assert.AreEqual(1, Islands(new Vector3Int(6, 3, 8), new Vector3Int(7, 8, 15)), "no wall: the roof comes down");
        }

        /// <summary>The player's case: ground bound on top, everything dug away around it and under it.</summary>
        [TestCase(1)]
        [TestCase(2)]
        [TestCase(3)]
        public void GroundBoundOnTop_DugOutAllRoundAndUnder_DoesNotHang(int thickness)
        {
            Fill(4, 19, 3, 12, 4, 19, Soil);
            Spray(9, 14, 13 - thickness, 12, 9, 14);                   // the top is bound
            Fill(7, 16, 3, 12 - thickness, 7, 16, Soil, 0);            // dug out under it…
            for (var y = 13 - thickness; y <= 12; y++)                 // …and all round it
            for (var z = 7; z <= 16; z++)
            for (var x = 7; x <= 16; x++)
                if (x < 9 || x > 14 || z < 9 || z > 14) Fill(x, x, y, y, z, z, Soil, 0);
            Assert.AreEqual(1, Islands(new Vector3Int(7, 3, 7), new Vector3Int(16, 12, 16)), "it hangs on nothing: it comes down");
        }

        /// <summary>A bound slab wider than the search around an edit: the edge of the search is not a support.</summary>
        [Test]
        public void ABoundSlab_WiderThanTheSearch_IsStillFoundHanging()
        {
            using var big = new VoxelGrid(64, 24, 24, 0.5f);
                        for (var y = 0; y <= 2; y++)
            for (var z = 0; z < 24; z++)
            for (var x = 0; x < 64; x++)
            {
                big.Density[big.Index(x, y, z)] = 255;
                big.Material[big.Index(x, y, z)] = Rock;
            }

            for (var y = 12; y <= 13; y++)
            for (var z = 8; z <= 15; z++)
            for (var x = 6; x <= 57; x++) // 26 m long, in mid-air
            {
                var i = big.Index(x, y, z);
                big.Density[i] = 255;
                big.Material[i] = Soil;
                big.Loose[i] = GroundFlags.Stable;
            }

            using var finder = new IslandFinder(big, _palette);
            Assert.AreEqual(1, finder.Find(new Vector3Int(30, 10, 10), new Vector3Int(32, 11, 12)),
                "the slab reaches far beyond the search box — and still hangs on nothing");
        }

        [Test]
        public void ABoundSlab_OnARockLedge_Holds()
        {
            Fill(4, 7, 3, 9, 8, 15, Rock);       // a rock ledge (standing on the rock floor)
            Fill(4, 15, 10, 11, 8, 15, Soil);    // a bound slab lying on it, 4 m out over nothing
            Spray(4, 15, 10, 11, 8, 15);
            Assert.AreEqual(0, Islands(new Vector3Int(8, 3, 8), new Vector3Int(15, 9, 15)), "rock under one end carries it");
        }
    }
}
